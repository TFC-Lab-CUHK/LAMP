"""
LAMP - Long-read Transcriptome Assembly Merge Platform

Command-line pipeline: merge per-sample assemblies, map reads, score candidates, filter and refine 3' ends.

Usage:
    lamp --gtf-files s1.gtf s2.gtf --fastq-files s1.fastq s2.fastq --genome genome.fa --output results/merged.gtf
"""
import argparse
import logging
import shlex
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from lamp import __version__
from lamp.common.cli_checks import (
    available_cpus,
    cdna_problem,
    file_problem,
    genome_problem,
    label_problem,
    output_problem,
    reads_problem,
)
from lamp.common.constants import DEFAULT_PLATFORM, PLATFORM_PRESETS
from lamp.common.model_io import PLATFORM_MODELS, load_model_bundle
from lamp.common.run_files import (
    changed_inputs,
    intermediate_dir_for,
    log_file_for,
    prepare_genome,
    record_inputs,
    remove_intermediate_files,
    run_inputs,
)
from lamp.common.utils import configure_cli_logging, resolve_sample_ids
from lamp.feature_extraction.cdna_reads import (
    CDNA_KITS,
    orientation_hint,
    prepare_cdna_samples,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL = PLATFORM_MODELS[DEFAULT_PLATFORM]


def resolve_platform(platform: Optional[str], model: Optional[str]) -> Tuple[str, Optional[str]]:
    """The platform to use: the one given, else the one the model is for (a bundled model, or one whose training
    recorded it), else ont-drna; with a note for the log when the model decides or disagrees."""
    recorded = None
    if model is not None:
        bundled = {path.resolve(): name for name, path in PLATFORM_MODELS.items()}
        recorded = bundled.get(Path(model).resolve())
        if recorded is None:
            recorded = load_model_bundle(model)["met_model"].training_metadata.get("platform")
    if platform is None:
        return (recorded, f"Platform {recorded}, from the model") if recorded else (DEFAULT_PLATFORM, None)
    if recorded and recorded != platform:
        return platform, f"--platform {platform} was given, but the model was trained for {recorded} data"
    return platform, None


def platform_settings(platform: str, model: Optional[str] = None, preset: Optional[str] = None) -> Tuple[str, str]:
    """Model bundle and minimap2 preset for a sequencing platform; a given model or preset takes precedence."""
    return (str(model) if model is not None else str(PLATFORM_MODELS[platform]),
            preset if preset is not None else PLATFORM_PRESETS[platform])


class LAMPPipeline:
    """Main LAMP pipeline controller"""
    
    def __init__(self, 
                 gtf_files: List[str],
                 fastq_files: List[str],
                 genome_fasta: str,
                 output: str,
                 sample_ids: Optional[List[str]] = None,
                 threads: int = available_cpus(),
                 minimap2_preset: Optional[str] = None,
                 min_sample_diversity: float = 0.2,
                 label: str = "LAMP",
                 force_remap: bool = False,
                 resume: bool = False,

                 # transcript assessment parameters
                 platform: Optional[str] = None,
                 cdna_kit: Optional[str] = None,
                 reads_oriented: bool = False,
                 model: Optional[str] = None,
                 met_min_score: Optional[float] = None,
                 set_min_score: Optional[float] = None,

                 # Post filtering parameters
                 min_expr_frac: float = 0.05,
                 trunc_expr_frac: float = 0.1,
                 
                 # Cleanup parameters
                 cleanup_intermediate: bool = True):

        """
        Initialize LAMP pipeline
        
        Args:
            gtf_files: List of input GTF files (one per sample)
            fastq_files: List of input FASTQ files (one per sample)
            genome_fasta: Reference genome FASTA file
            output: Output GTF file path
            sample_ids: Optional list of sample IDs (auto-generated if None)
            threads: Number of threads for parallel processing
            minimap2_preset: Minimap2 preset for alignment (default: the one for ``platform``)
            min_sample_diversity: Minimum sample diversity for filtering (ratio or absolute count)
            label: Prefix for gene and transcript IDs (default: 'LAMP')
            force_remap: Whether to force remapping even if streamed metrics exist
            resume: Whether to resume from cached intermediate results (default: False)
            platform: Sequencing data type ('ont-drna', 'ont-cdna' or 'pacbio'): bundled model and minimap2 preset
                (default: the platform ``model`` is for, else 'ont-drna')
            cdna_kit: With 'ont-cdna': the cDNA kit, for orienting the reads with pychopper
            reads_oriented: With 'ont-cdna': the reads are already oriented
            model: Path to a model bundle (default: the bundled model for ``platform``)
            min_expr_frac: Minimum expression relative to the locus's most-expressed transcript
            trunc_expr_frac: Maximum fragment/parent expression ratio for removing a truncated fragment
            cleanup_intermediate: Whether to remove intermediate files after pipeline completion (default: True)
            met_min_score: Optional multi-exon confidence cutoff overriding the one stored in the model
            set_min_score: Optional single-exon confidence cutoff overriding the one stored in the model

        """
        self.gtf_files = gtf_files
        self.fastq_files = fastq_files
        self.genome_fasta = genome_fasta
        self.output = output
        self.threads = threads
        self.platform, platform_note = resolve_platform(platform, model)
        self.model, self.minimap2_preset = platform_settings(self.platform, model, minimap2_preset)
        self.cdna_kit = cdna_kit
        self.reads_oriented = reads_oriented
        if platform == "ont-cdna" and cdna_kit is None and not reads_oriented:
            raise ValueError("Nanopore cDNA reads need cdna_kit (to orient them with pychopper) or reads_oriented=True")
        self.min_sample_diversity = min_sample_diversity
        self.label = label
        self.force_remap = force_remap
        self.resume = resume
        self.met_min_score = met_min_score
        self.set_min_score = set_min_score
        self.cleanup_intermediate = cleanup_intermediate
        self.n_samples = len(gtf_files)

        # Store filtering parameters
        self.min_expr_frac = min_expr_frac
        self.trunc_expr_frac = trunc_expr_frac

        self.sample_ids = resolve_sample_ids(gtf_files, sample_ids)

        if len(self.fastq_files) != len(self.gtf_files):
            logger.warning("Number of FASTQ files does not match number of GTF files")
        
        # Intermediate files go next to the output GTF, in a directory named after it
        self.intermediate_dir = intermediate_dir_for(output)
        self.intermediate_dir.mkdir(parents=True, exist_ok=True)
        
        # Results storage
        self.transcript_collection = None
        self.single_exon_merged = None
        self.multi_exon_merged = None
        self.renamed_single_exon = None
        self.renamed_multi_exon = None
        self.locus_info = None
        self.alignment_result = None
        self.reads_info = None
        self.boundary_junc_ref = None
        self.met_features = None
        self.set_features = None
        self.pu_confidence = None
        self.apa_results = None

        # Log initialization details
        logger.info("=" * 60)
        logger.info(f"Initialized LAMP pipeline with {len(gtf_files)} samples")
        logger.info(f"Output GTF: {self.output}")
        if platform_note:
            (logger.warning if platform is not None else logger.info)(platform_note)
        logger.info(f"Platform: {self.platform}, model: {self.model}")
        logger.info(f"Threads: {threads}, Minimap2 preset: {self.minimap2_preset}")
        
    def run_parsing(self) -> Dict[str, Dict]:
        """Step 1: Parse GTF files"""
        logger.info("=" * 60)
        logger.info("STEP 1: Parsing GTF files")
        logger.info("-" * 60)
        
        # Import parsers module
        from lamp.parsers.input_parser import InputParser
        
        parser = InputParser()
        self.transcript_collection = parser.parse_multiple_gtf_files(
            self.gtf_files,
            sample_ids=self.sample_ids,
            log_stats=True
        )
        
        return self.transcript_collection
    
    def run_collapse(self) -> Tuple[Dict, Dict]:
        """Step 2: Collapse/merge transcripts"""
        logger.info("=" * 60)
        logger.info("STEP 2: Collapsing transcripts")
        logger.info("-" * 60)
        
        if self.transcript_collection is None:
            raise ValueError("Must run parsing before collapse")
        
        # Import collapse module
        from lamp.parsers.collapse import TranscriptMerger
        
        merger = TranscriptMerger()
        self.single_exon_merged, self.multi_exon_merged = merger.process_transcript_collection(
            self.transcript_collection
        )
        
        logger.info(f"Collapsed to {len(self.single_exon_merged)} single-exon and {len(self.multi_exon_merged)} multi-exon transcripts")
        return self.single_exon_merged, self.multi_exon_merged
    
    def run_grouping(self) -> Tuple[Dict, Dict, Dict]:
        """Step 3: Group transcripts by loci"""
        logger.info("=" * 60)
        logger.info("STEP 3: Grouping transcripts by loci")
        logger.info("-" * 60)
        
        # Import grouping module
        from lamp.parsers.transcript_grouping import group_wrapper
        self.renamed_single_exon, self.renamed_multi_exon, self.locus_info = group_wrapper(
            self.multi_exon_merged,
            self.single_exon_merged,
            str(self.intermediate_dir),
            self.label,
            self.resume
        )
        
        logger.info(f"Grouped into {len(self.locus_info)} loci")
        logger.info(f"Final counts: {len(self.renamed_single_exon)} single-exon, {len(self.renamed_multi_exon)} multi-exon")
        
        return self.renamed_single_exon, self.renamed_multi_exon, self.locus_info
    
    def run_alignment(self) -> Dict[str, str]:
        """Step 4: Map reads to transcripts"""
        logger.info("=" * 60)
        logger.info("STEP 4: Mapping reads to transcripts")
        logger.info("-" * 60)
        
        if self.renamed_single_exon is None or self.renamed_multi_exon is None:
            raise ValueError("Must run grouping before alignment")
        
        # Import alignment module
        from lamp.feature_extraction.alignment import MappingToTranscriptome
        
        pipeline = MappingToTranscriptome(
            genome_fasta=self.genome_fasta,
            intermediate_dir=str(self.intermediate_dir),
            total_threads=self.threads,
            minimap2_preset=self.minimap2_preset,
            resume=self.resume,
            orientation_hint=orientation_hint(self.platform, self.reads_oriented),
        )
        
        self.alignment_result = pipeline.run(
            self.renamed_multi_exon,
            self.renamed_single_exon,
            self.prepare_reads(),
            force_remap=self.force_remap,
            sample_ids=self.sample_ids,
        )
        
        logger.info(f"Successfully mapped reads for {len(self.alignment_result)} samples")
        return self.alignment_result
    
    def run_extraction(self) -> Tuple[Dict, Dict]:
        """Step 5: Extract support metrics from alignments"""
        logger.info("=" * 60)
        logger.info("STEP 5: Extracting support metrics")
        logger.info("-" * 60)
        
        if self.alignment_result is None:
            raise ValueError("Must run alignment before extraction")
        
        if self.renamed_single_exon is None or self.renamed_multi_exon is None:
            raise ValueError("Must run grouping before extraction")

        from lamp.feature_extraction.extraction import cache_streamed_metrics

        self.reads_info, self.boundary_junc_ref = cache_streamed_metrics(
            self.alignment_result, str(self.intermediate_dir))

        return self.reads_info, self.boundary_junc_ref
    
    def run_feature_processing(self) -> Tuple[Dict, Dict]:
        """Step 6: Process extracted features for classification"""
        logger.info("=" * 60)
        logger.info("STEP 6: Processing transcript features")
        logger.info("-" * 60)
        
        if self.reads_info is None:
            raise ValueError("Must run extraction before feature processing")
        
        # Import feature processing modules
        from lamp.feature_extraction.met_processing import met_feature_extraction
        from lamp.feature_extraction.set_processing import set_feature_extraction

        self.met_features = met_feature_extraction(self.reads_info, self.threads, str(self.intermediate_dir))

        self.set_features = set_feature_extraction(self.reads_info, self.threads, str(self.intermediate_dir))
        return self.met_features, self.set_features
    
    def run_prioritization(self) -> Dict:
        """Step 7: PU learning-based prioritization of transcripts"""
        logger.info("=" * 60)
        logger.info("STEP 7: Starting transcripts assessment and prioritization")
        logger.info("-" * 60)
        
        if self.met_features is None and self.set_features is None:
            raise ValueError("No valid transcript found for prioritization")
        
        # Import prioritization module
        from lamp.core.prioritizer import TranscriptPrioritizer
        
        predictor = TranscriptPrioritizer(self.model, threads=self.threads)
        met_input, set_input = self.run_pool_features()
        self.pu_confidence = predictor.run_prioritization(met_input, set_input)

        return self.pu_confidence

    def run_pool_features(self) -> Tuple[Dict, Dict]:
        """Step 7a: Candidate-pool features (splice motifs, junction support, fragment families, context)."""
        from lamp.common.utils import check_pickle_md5, load_pickle, save_pickle
        from lamp.feature_extraction.pool_features import (
            compute_pool_features,
            merge_feature_records,
            pool_cache_signature,
        )

        cache = self.intermediate_dir / "pool_features.pkl"
        signature = pool_cache_signature(self.n_samples, self.genome_fasta, self.renamed_multi_exon,
                                         self.renamed_single_exon, self.met_features or {}, self.set_features or {})
        cached = load_pickle(cache) if self.resume and check_pickle_md5(cache) else None
        if isinstance(cached, dict) and cached.get("signature") == signature:
            logger.info(f"Loading cached pool features from {cache}")
            met_pool, set_pool = cached["met"], cached["set"]
        else:
            if cached is not None:
                logger.info("Cached pool features do not match the current inputs; recomputing")
            logger.info("Computing candidate-pool features")
            met_pool, set_pool = compute_pool_features(
                self.renamed_multi_exon, self.renamed_single_exon,
                self.met_features or {}, self.set_features or {},
                n_samples=self.n_samples, genome_fasta=self.genome_fasta,
            )
            save_pickle({"signature": signature, "met": met_pool, "set": set_pool}, cache)
        return (merge_feature_records(self.met_features or {}, met_pool),
                merge_feature_records(self.set_features or {}, set_pool))

    def run_post_filtering(self) -> Dict:
        """Step 8: Post-filtering of transcripts"""
        logger.info("=" * 60)
        logger.info("STEP 8: Starting post-filtering")
        logger.info("-" * 60)
        
        if self.pu_confidence is None or self.locus_info is None:
            raise ValueError("Must run prioritization and grouping before filtering")
        
        # Import filtering module
        from lamp.core.post_filtering import PostFilter

        post_filter = PostFilter(
            model_path=self.model,
            genome_fasta=self.genome_fasta,
            output_dir=self.intermediate_dir,
            min_expr_frac=self.min_expr_frac,
            min_sample_diversity=self.min_sample_diversity,
            fragment_expression_ratio=self.trunc_expr_frac,
            met_cutoff=self.met_min_score,
            set_cutoff=self.set_min_score,
        )
        
        self.pu_confidence = post_filter.apply_filtering(
            self.pu_confidence,
            self.locus_info,
            self.renamed_multi_exon
        )
        
        return self.pu_confidence

    def run_apa_finding(self) -> Dict:
        """Step 9: Refine transcript end sites (APA finding)"""
        logger.info("=" * 60)
        logger.info("STEP 9: Refine transcript end sites")
        logger.info("-" * 60)
        
        if self.pu_confidence is None:
            raise ValueError("Must run post-filtering before APA finding")
        
        # Import APA finding module
        from lamp.core.apa_finder import ParallelTESAnalyzer
        apa_finder = ParallelTESAnalyzer(min_sharpness=0.5, n_jobs=self.threads)
        self.apa_results = apa_finder.analyze_tes(
            self.reads_info, 
            self.pu_confidence)
        
        return self.apa_results
    
    def write_high_confidence_gtf(self) -> str:
        """Step 10: Write high-confidence transcripts to GTF file"""
        logger.info("=" * 60)
        logger.info("STEP 10: Writing high-confidence GTF")
        
        if self.apa_results is None:
            raise ValueError("Must run APA finding before writing GTF")
        
        # Import GTF writer module
        from lamp.parsers.gtf_writer import GTFWriter

        writer = GTFWriter(self.output, self.label)
        return writer.write_gtf(self.renamed_multi_exon,
                                self.renamed_single_exon,
                                self.pu_confidence,
                                self.apa_results,
                                self.boundary_junc_ref
                                )
    
    def prepare_run_files(self) -> None:
        """Check --resume against the inputs of the previous run, clear stale results, prepare the genome."""
        inputs = run_inputs(self.gtf_files, self.fastq_files, self.genome_fasta, self.sample_ids, self.label,
                            self.minimap2_preset, self.read_preparation())
        if self.resume:
            changed = changed_inputs(self.intermediate_dir, inputs)
            if changed is None:
                logger.info(f"No previous run found in {self.intermediate_dir}; running from the beginning")
                self.resume = False
            elif changed:
                logger.warning(f"Inputs or settings differ from the previous run ({', '.join(changed)}); "
                               "running from the beginning")
                self.resume = False
        if not self.resume:
            remove_intermediate_files(self.intermediate_dir)
            self.intermediate_dir.mkdir(parents=True, exist_ok=True)
        record_inputs(self.intermediate_dir, inputs)
        self.genome_fasta = prepare_genome(self.genome_fasta, self.intermediate_dir, reuse=self.resume)

    def read_preparation(self) -> str:
        """How reads are prepared before mapping (part of the inputs checked by --resume)."""
        if self.platform != "ont-cdna":
            return ""
        return "oriented by the user" if self.reads_oriented else f"pychopper {self.cdna_kit}"

    def prepare_reads(self) -> List[str]:
        """Reads to map: Nanopore cDNA reads are oriented (pychopper) and the strand-switching primer rest is cut."""
        if self.platform != "ont-cdna":
            return list(self.fastq_files)
        logger.info("Preparing Nanopore cDNA reads")
        kit = None if self.reads_oriented else self.cdna_kit
        return prepare_cdna_samples(self.fastq_files, self.sample_ids, self.intermediate_dir, kit, self.threads,
                                    reuse=self.resume)

    def run_complete_pipeline(self) -> None:
        """Run the complete LAMP pipeline"""
        logger.info("=" * 60)
        logger.info("STARTING COMPLETE LAMP PIPELINE")
        
        start_time = time.time()
        
        self.prepare_run_files()

        # Steps 1-3: Parse, collapse, and group transcripts
        if self.resume:
            logger.info("Resuming from the previous run...")
            try:
                self.run_grouping()
                logger.info("Successfully resumed")
            except Exception as e:
                logger.warning(f"Cached grouping results are not usable ({e}); running from the beginning")
                self.resume = False
        
        if not self.resume:
            self.run_parsing()
            self.run_collapse()
            self.run_grouping()
        
        # Step 4: Map reads
        self.run_alignment()
        
        # Step 5: Extract support metrics
        self.run_extraction()
        
        # Step 6: Process features
        self.run_feature_processing()

        # Step 7: Prioritize transcripts
        self.run_prioritization()

        # Step 8: Post-filtering
        self.run_post_filtering()

        # Step 9: Find APA sites
        self.run_apa_finding()

        # Step 10: Write high-confidence GTF
        self.write_high_confidence_gtf()

        elapsed_time = time.time() - start_time
        
        # Cleanup intermediate files if requested
        if self.cleanup_intermediate:
            logger.info("=" * 60)
            logger.info("Cleaning up intermediate files...")
            remove_intermediate_files(self.intermediate_dir)
        
        logger.info("=" * 60)
        logger.info("LAMP PIPELINE COMPLETED!")
        logger.info(f"Total runtime: {elapsed_time:.2f} seconds ({elapsed_time/60:.1f} minutes)")
        logger.info(f"Results saved to: {self.output}")
        logger.info("=" * 60)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lamp",
        description="LAMP - Long-read Transcriptome Assembly Merge Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage with Nanopore data
    lamp --gtf-files s1.gtf s2.gtf --fastq-files s1.fastq s2.fastq --genome genome.fa --output results/merged.gtf
    """
    )
    
    # Required arguments
    parser.add_argument('--gtf-files', nargs='+', required=True,
                       help='Input GTF files (one per sample)')
    parser.add_argument('--fastq-files', nargs='+', required=True,
                       help='Reads, one file per sample in the order of --gtf-files (FASTQ or FASTA, plain or '
                            'gzip-compressed)')
    parser.add_argument('--genome', dest='genome_fasta', required=True,
                       help='Reference genome FASTA file (plain or gzip-compressed)')
    parser.add_argument('--output', required=True,
                       help='Output GTF file path')
    
    # Optional arguments
    parser.add_argument('--platform', choices=list(PLATFORM_MODELS), default=None,
                       help='Sequencing data type: Nanopore direct RNA, Nanopore cDNA or PacBio; selects the bundled '
                            'model and the minimap2 preset (default: the platform --model was trained for, else '
                            'ont-drna)')
    parser.add_argument('--cdna-kit', choices=CDNA_KITS, default=None,
                       help='Nanopore cDNA kit (e.g. PCS114), for orienting the reads with pychopper; required with '
                            '--platform ont-cdna unless --reads-oriented')
    parser.add_argument('--reads-oriented', action='store_true',
                       help='With --platform ont-cdna: the reads are already oriented (e.g. by pychopper)')
    parser.add_argument('--model', default=None,
                       help='Path to a model bundle, e.g. from lamp-train (default: the bundled model for --platform)')
    parser.add_argument('--met-min-score', type=float, default=None,
                       help="Multi-exon confidence cutoff overriding the one stored in the model "
                            "(bundled models: 0.35, pacbio 0.40; ~0.50 gives a high-precision catalogue)")
    parser.add_argument('--set-min-score', type=float, default=None,
                       help="Single-exon confidence cutoff overriding the one stored in the model "
                            "(bundled models: 0.70)")
    parser.add_argument('--label', default='LAMP',
                       help="Prefix for gene and transcript IDs: letters, digits, '_' and '-' (default: LAMP)")
    parser.add_argument('--sample-ids', nargs='*',
                       help='Sample IDs, one per sample (default: the GTF file names)')
    parser.add_argument('--threads', type=int, default=available_cpus(),
                       help='CPU threads for alignment, feature extraction, prediction and end-site analysis '
                            '(default: all CPUs available to the run)')
    parser.add_argument('--minimap2-preset', default=None,
                       choices=['map-ont', 'map-hifi', 'map-pb', 'splice', 'sr'],
                       help='minimap2 preset (default: map-hifi for --platform pacbio, otherwise map-ont)')
    parser.add_argument('--min-sample-diversity', type=float, default=0.2,
                       help='Minimum sample support: values in (0, 1) are a fraction of samples, values >= 1 a sample count (default: 0.2)')
    parser.add_argument('--min-expr-frac', type=float, default=0.05,
                        help="Minimum expression relative to the locus's most-expressed transcript (default: 0.05)")
    parser.add_argument('--trunc-expr-frac', type=float, default=0.1,
                        help='Maximum fragment/parent expression ratio for removing a truncated fragment (default: 0.1)')
    parser.add_argument('--force-remap', action='store_true',
                       help='Force remapping even if streamed metrics exist')
    parser.add_argument('--resume', action='store_true',
                       help='Reuse the intermediate results of a previous run with the same inputs and settings')
    parser.add_argument('--no-cleanup', dest='cleanup_intermediate', action='store_false',
                       help='Keep intermediate files after pipeline completion (default: cleanup)')
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    return parser


def _validate_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject bad inputs before the (long) run starts."""
    if len(args.gtf_files) != len(args.fastq_files):
        parser.error("Number of GTF files must match number of FASTQ files")
    if args.model is not None:
        try:
            load_model_bundle(args.model)
        except (OSError, ValueError) as error:
            parser.error(f"--model: {error}")
    platform, _ = resolve_platform(args.platform, args.model)
    problems = [file_problem(path, "GTF") for path in args.gtf_files]
    problems += [reads_problem(path) for path in args.fastq_files]
    problems += [genome_problem(args.genome_fasta), label_problem(args.label), output_problem(args.output),
                 cdna_problem(platform, args.cdna_kit, args.reads_oriented, args.fastq_files)]
    for problem in problems:
        if problem:
            parser.error(problem)
    intermediate = intermediate_dir_for(args.output).resolve()
    for path in [*args.gtf_files, *args.fastq_files, args.genome_fasta]:
        if intermediate in Path(path).resolve().parents:
            parser.error(f"{path} is inside {intermediate}, which LAMP clears at the start of a run; move it elsewhere")
    if args.threads < 1:
        parser.error(f"--threads must be >= 1, got {args.threads}")
    try:
        resolve_sample_ids(args.gtf_files, args.sample_ids)
    except ValueError as error:
        parser.error(str(error))
    for option, value in (("--met-min-score", args.met_min_score), ("--set-min-score", args.set_min_score)):
        if value is not None and not 0.0 < value < 1.0:
            parser.error(f"{option} must lie between 0 and 1, got {value}")
    if not 0.0 <= args.min_expr_frac <= 1.0:
        parser.error(f"--min-expr-frac must lie between 0 and 1, got {args.min_expr_frac}")
    if args.min_sample_diversity < 0:
        parser.error(f"--min-sample-diversity must be >= 0, got {args.min_sample_diversity}")
    if args.trunc_expr_frac < 0:
        parser.error(f"--trunc-expr-frac must be >= 0, got {args.trunc_expr_frac}")
    if shutil.which("minimap2") is None:
        parser.error("minimap2 was not found on PATH; install it (e.g. `conda install -c bioconda minimap2`)")


def _warn_about_settings(args: argparse.Namespace) -> None:
    cpus = available_cpus()
    if args.threads > cpus:
        logger.warning(f"--threads {args.threads} exceeds the {cpus} CPUs available to this run; this slows it down")
    n_samples = len(args.gtf_files)
    if args.min_sample_diversity >= 1 and args.min_sample_diversity > n_samples:
        logger.warning(f"--min-sample-diversity {args.min_sample_diversity:g} exceeds the number of samples "
                       f"({n_samples}); the expression filter then ignores sample support")


def main():
    """Command-line entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    _validate_arguments(parser, args)

    log_file = log_file_for(args.output)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    configure_cli_logging(log_file, verbose=args.verbose)
    warnings.filterwarnings("ignore")  # keep CLI output free of third-party warnings
    logger.info(f"lamp {__version__}: {shlex.join(['lamp', *sys.argv[1:]])}")
    _warn_about_settings(args)

    # Create and run pipeline
    pipeline = LAMPPipeline(
        gtf_files=args.gtf_files,
        fastq_files=args.fastq_files,
        genome_fasta=args.genome_fasta,
        output=args.output,
        sample_ids=args.sample_ids,
        threads=args.threads,
        minimap2_preset=args.minimap2_preset,
        platform=args.platform,
        cdna_kit=args.cdna_kit,
        reads_oriented=args.reads_oriented,
        force_remap=args.force_remap,
        resume=args.resume,
        min_sample_diversity=args.min_sample_diversity,
        model=args.model,
        met_min_score=args.met_min_score,
        set_min_score=args.set_min_score,
        min_expr_frac=args.min_expr_frac,
        trunc_expr_frac=args.trunc_expr_frac,
        label=args.label,
        cleanup_intermediate=args.cleanup_intermediate
    )

    try:
        pipeline.run_complete_pipeline()
    except KeyboardInterrupt:
        logger.error("Interrupted")
        sys.exit(130)
    except Exception as error:
        logger.error(f"Pipeline execution failed: {error} (details in {log_file})", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
