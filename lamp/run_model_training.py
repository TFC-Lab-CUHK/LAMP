"""Extract LAMP training features and optionally train a model bundle."""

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
    output_dir_problem,
    reads_problem,
)
from lamp.common.constants import DEFAULT_PLATFORM, PLATFORM_PRESETS
from lamp.common.model_io import PLATFORM_MODELS
from lamp.common.run_files import (
    DECOMPRESSED_GENOME,
    prepare_genome,
    remove_prepared_reads,
)
from lamp.common.utils import (
    configure_cli_logging,
    count_gtf_transcripts,
    gtf_chromosomes,
    natural_sort_key,
    resolve_sample_ids,
    save_pickle,
)
from lamp.feature_extraction.alignment import MappingToTranscriptome
from lamp.feature_extraction.cdna_reads import (
    CDNA_KITS,
    orientation_hint,
    prepare_cdna_samples,
)
from lamp.feature_extraction.extraction import cache_streamed_metrics
from lamp.feature_extraction.met_processing import MetFeatureProcessor
from lamp.feature_extraction.set_processing import SetFeatureProcessor
from lamp.parsers.collapse import TranscriptMerger
from lamp.parsers.input_parser import InputParser
from lamp.parsers.transcript_grouping import group_wrapper
from lamp.training.train_v2 import check_training_positives, train_v2_bundle

logger = logging.getLogger(__name__)


class ModelTrainingPipeline:
    """Feature extraction plus optional model training for LAMP."""

    def __init__(self,
                 gtf_files: List[str],
                 fastq_files: List[str],
                 genome_fasta: str,
                 output_dir: str,
                 sample_ids: Optional[List[str]] = None,
                 threads: int = available_cpus(),
                 minimap2_preset: Optional[str] = None,
                 label: str = "LAMP",
                 force_remap: bool = False,
                 train_model: bool = False,
                 positive_gtf: Optional[str] = None,
                 overlap_threshold: float = 0.5,
                 met_cutoff: Optional[float] = None,
                 set_cutoff: Optional[float] = None,
                 n_bags: int = 25,
                 exclude_chromosomes: Optional[List[str]] = None,
                 platform: str = DEFAULT_PLATFORM,
                 cdna_kit: Optional[str] = None,
                 reads_oriented: bool = False):
        self.gtf_files = gtf_files
        self.fastq_files = fastq_files
        self.genome_fasta = genome_fasta
        self.output_dir = Path(output_dir)
        self.sample_ids = resolve_sample_ids(gtf_files, sample_ids)
        self.threads = threads
        self.platform = platform
        self.minimap2_preset = minimap2_preset or PLATFORM_PRESETS[platform]
        self.cdna_kit = cdna_kit
        self.reads_oriented = reads_oriented
        if platform == "ont-cdna" and cdna_kit is None and not reads_oriented:
            raise ValueError("Nanopore cDNA reads need cdna_kit (to orient them with pychopper) or reads_oriented=True")
        self.label = label
        self.force_remap = force_remap
        self.train_model = train_model
        self.positive_gtf = positive_gtf
        self.overlap_threshold = overlap_threshold
        self.met_cutoff = met_cutoff
        self.set_cutoff = set_cutoff
        self.n_bags = n_bags
        self.exclude_chromosomes = list(exclude_chromosomes or [])

        self.intermediate_dir = self.output_dir / "intermediate"
        self.models_dir = self.output_dir / "models"
        self.output_model = self.models_dir / "pretrained_model.zip"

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
        self.training_results = None

        self._validate_configuration()
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.intermediate_dir.mkdir(exist_ok=True)
        if self.train_model:
            self.models_dir.mkdir(exist_ok=True)

        logger.info("=" * 60)
        logger.info(f"Initialized LAMP training pipeline with {len(gtf_files)} samples")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Platform: {platform}, threads: {threads}, minimap2 preset: {self.minimap2_preset}")
        logger.info(f"Training mode: {'enabled' if train_model else 'feature extraction only'}")
        if self.train_model:
            logger.info(f"Model output: {self.output_model}")

    def _validate_configuration(self) -> None:
        if len(self.gtf_files) != len(self.fastq_files):
            raise ValueError("Number of GTF files must match number of FASTQ files")
        if self.train_model and not self.positive_gtf:
            raise ValueError("--positive-gtf is required when --train-model is enabled")

    def run_parsing(self) -> Dict[str, Dict]:
        """Step 1: Parse input GTF files."""
        logger.info("=" * 60)
        logger.info("STEP 1: Parsing GTF files")
        parser = InputParser()
        self.transcript_collection = parser.parse_multiple_gtf_files(
            self.gtf_files,
            sample_ids=self.sample_ids,
            log_stats=True,
        )
        return self.transcript_collection

    def run_collapse(self) -> Tuple[Dict, Dict]:
        """Step 2: Collapse equivalent transcripts across samples."""
        logger.info("=" * 60)
        logger.info("STEP 2: Collapsing transcripts")
        if self.transcript_collection is None:
            raise ValueError("Must run parsing before collapse")

        self.single_exon_merged, self.multi_exon_merged = TranscriptMerger().process_transcript_collection(
            self.transcript_collection
        )
        logger.info(
            f"Collapsed to {len(self.single_exon_merged)} single-exon and "
            f"{len(self.multi_exon_merged)} multi-exon transcripts"
        )
        return self.single_exon_merged, self.multi_exon_merged

    def run_grouping(self) -> Tuple[Dict, Dict, Dict]:
        """Step 3: Assign collapsed transcripts to loci and stable IDs."""
        logger.info("=" * 60)
        logger.info("STEP 3: Grouping transcripts by loci")
        if self.single_exon_merged is None or self.multi_exon_merged is None:
            raise ValueError("Must run collapse before grouping")

        self.renamed_single_exon, self.renamed_multi_exon, self.locus_info = group_wrapper(
            self.multi_exon_merged,
            self.single_exon_merged,
            str(self.intermediate_dir),
            self.label,
        )
        logger.info(f"Grouped into {len(self.locus_info)} loci")
        return self.renamed_single_exon, self.renamed_multi_exon, self.locus_info

    def check_positives(self) -> None:
        """Stop before read mapping if the positive GTF leaves a model with too few positives."""
        logger.info("=" * 60)
        logger.info("Checking positives before mapping reads")
        check_training_positives(self.positive_gtf, self.renamed_multi_exon, self.renamed_single_exon,
                                 overlap_threshold=self.overlap_threshold,
                                 exclude_chromosomes=self.exclude_chromosomes)

    def run_alignment(self):
        """Step 4: Stream minimap2 PAF into read-support feature extraction."""
        logger.info("=" * 60)
        logger.info("STEP 4: Mapping reads to transcripts")
        if self.renamed_single_exon is None or self.renamed_multi_exon is None:
            raise ValueError("Must run grouping before alignment")

        fastq_files = list(self.fastq_files)
        if self.platform == "ont-cdna":
            logger.info("Preparing Nanopore cDNA reads")
            kit = None if self.reads_oriented else self.cdna_kit
            fastq_files = prepare_cdna_samples(self.fastq_files, self.sample_ids, self.intermediate_dir, kit,
                                               self.threads)
        mapper = MappingToTranscriptome(
            genome_fasta=self.genome_fasta,
            intermediate_dir=str(self.intermediate_dir),
            total_threads=self.threads,
            minimap2_preset=self.minimap2_preset,
            orientation_hint=orientation_hint(self.platform, self.reads_oriented),
        )
        self.alignment_result = mapper.run(
            self.renamed_multi_exon,
            self.renamed_single_exon,
            fastq_files,
            force_remap=self.force_remap,
            sample_ids=self.sample_ids,
        )
        logger.info(f"Successfully mapped reads for {len(self.alignment_result)} samples")
        return self.alignment_result

    def run_extraction(self) -> Tuple[Dict, Dict]:
        """Step 5: Save streamed read metrics."""
        logger.info("=" * 60)
        logger.info("STEP 5: Extracting support metrics")
        if self.alignment_result is None:
            raise ValueError("Must run alignment before extraction")

        self.reads_info, self.boundary_junc_ref = cache_streamed_metrics(
            self.alignment_result, str(self.intermediate_dir))
        return self.reads_info, self.boundary_junc_ref

    def run_feature_processing(self) -> Tuple[Dict, Dict]:
        """Step 6: Convert read metrics into MET and SET training features."""
        logger.info("=" * 60)
        logger.info("STEP 6: Processing features for training")
        if self.reads_info is None:
            raise ValueError("Must run extraction before feature processing")

        self.met_features = MetFeatureProcessor(self.threads).calculate_features(self.reads_info)
        self.set_features = SetFeatureProcessor(self.threads).calculate_features(self.reads_info)
        logger.info(f"Processed {len(self.met_features)} multi-exon transcript features")
        logger.info(f"Processed {len(self.set_features)} single-exon transcript features")
        return self.met_features, self.set_features

    def save_features(self) -> None:
        """Save feature and transcript artifacts needed for standalone training."""
        logger.info("=" * 60)
        logger.info("Saving training artifacts")
        if self.met_features is None or self.set_features is None:
            raise ValueError("Must run feature processing before saving artifacts")

        save_pickle({
            'met_features': self.met_features,
            'set_features': self.set_features,
        }, self.output_dir / "features.pkl", save_md5=False)
        save_pickle(self.reads_info, self.output_dir / "reads_info.pkl", save_md5=False)
        save_pickle({
            'boundary_junc_ref': self.boundary_junc_ref,
            'locus_info': self.locus_info,
            'renamed_multi_exon': self.renamed_multi_exon,
            'renamed_single_exon': self.renamed_single_exon,
        }, self.output_dir / "transcript_data.pkl", save_md5=False)
        logger.info(f"Saved training artifacts to {self.output_dir}")

    def run_model_training(self) -> Dict:
        """Step 7: Train and save a LAMP model bundle (.zip)."""
        logger.info("=" * 60)
        logger.info("STEP 7: Training PU learning models")
        if self.met_features is None or self.set_features is None:
            raise ValueError("Must run feature processing before model training")
        if self.renamed_multi_exon is None or self.renamed_single_exon is None:
            raise ValueError("Must run grouping before model training")

        self.training_results = train_v2_bundle(
            met_features=self.met_features,
            set_features=self.set_features,
            met_transcripts=self.renamed_multi_exon,
            set_transcripts=self.renamed_single_exon,
            positive_gtf_file=self.positive_gtf,
            genome_fasta=self.genome_fasta,
            n_samples=len(self.gtf_files),
            output_model=str(self.output_model),
            met_cutoff=self.met_cutoff,
            set_cutoff=self.set_cutoff,
            n_bags=self.n_bags,
            exclude_chromosomes=self.exclude_chromosomes,
            overlap_threshold=self.overlap_threshold,
            n_jobs=self.threads,
            check_positives=False,  # done by check_positives() before read mapping
            fallback_model=PLATFORM_MODELS[self.platform],
            extra_metadata={"platform": self.platform},  # lamp --model uses it as the default --platform
        )
        return self.training_results


    def run_full_pipeline(self) -> None:
        """Run feature extraction and optional model training end to end."""
        logger.info("=" * 60)
        logger.info("STARTING LAMP MODEL TRAINING PIPELINE")
        start_time = time.time()
        self.genome_fasta = prepare_genome(self.genome_fasta, self.intermediate_dir)
        try:
            self.run_parsing()
            self.run_collapse()
            self.run_grouping()
            if self.train_model:
                self.check_positives()
            self.run_alignment()
            self.run_extraction()
            self.run_feature_processing()
            self.save_features()

            if self.train_model:
                self.run_model_training()
                logger.info(f"Model can be used with: lamp --model {self.output_model} (the model records "
                            f"--platform {self.platform})")
            else:
                logger.info("Model training skipped; use --train-model with --positive-gtf to enable it")
        finally:
            (self.intermediate_dir / DECOMPRESSED_GENOME).unlink(missing_ok=True)
            remove_prepared_reads(self.intermediate_dir)

        elapsed_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info(f"Pipeline completed in {elapsed_time:.2f} seconds ({elapsed_time / 60:.1f} minutes)")
        logger.info(f"Output directory: {self.output_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lamp-train",
        description="Train a LAMP model on your own samples: extract features from the assemblies and reads, then "
                    "(with --train-model) train a model bundle for `lamp --model`.",
    )
    parser.add_argument('--gtf-files', nargs='+', required=True, help='Input GTF files, one per sample')
    parser.add_argument('--fastq-files', nargs='+', required=True,
                        help='Reads, one file per sample in the order of --gtf-files (FASTQ or FASTA, plain or '
                             'gzip-compressed)')
    parser.add_argument('--genome', dest='genome_fasta', required=True,
                        help='Reference genome FASTA file (plain or gzip-compressed)')
    parser.add_argument('--output-dir', required=True, help='Output directory for features and models')
    parser.add_argument('--train-model', action='store_true', help='Train a model (otherwise only extract features)')
    parser.add_argument('--positive-gtf',
                        help='GTF of trusted transcripts (e.g. GENCODE high-confidence), used as positives; required '
                             'with --train-model')
    parser.add_argument('--overlap-threshold', type=float, default=0.5,
                        help='Overlap required to match single-exon candidates to positives (default: 0.5)')
    parser.add_argument('--met-cutoff', type=float, default=None,
                        help='Multi-exon decision cutoff stored in the model (default: chosen on a held-out '
                             'chromosome, the one with the most positive transcripts, at 90%% multi-exon recall)')
    parser.add_argument('--set-cutoff', type=float, default=None,
                        help='Single-exon decision cutoff stored in the model (default: chosen on the same held-out '
                             'chromosome to match the multi-exon precision)')
    parser.add_argument('--n-bags', type=int, default=25, help='Number of PU bags (default: 25)')
    parser.add_argument('--exclude-chromosomes', nargs='*', default=[],
                        help='Chromosomes withheld from training (e.g. to evaluate on a held-out chromosome)')
    parser.add_argument('--label', default='LAMP',
                        help="Prefix for gene and transcript IDs: letters, digits, '_' and '-' (default: LAMP)")
    parser.add_argument('--sample-ids', nargs='*', help='Sample IDs, one per sample (default: the GTF file names)')
    parser.add_argument('--threads', type=int, default=available_cpus(),
                        help='CPU threads (default: all CPUs available to the run)')
    parser.add_argument('--platform', choices=list(PLATFORM_MODELS), default=DEFAULT_PLATFORM,
                        help='Sequencing data type: sets the minimap2 preset, and the bundled single-exon model used '
                             'if no single-exon model can be trained (default: ont-drna)')
    parser.add_argument('--cdna-kit', choices=CDNA_KITS, default=None,
                        help='Nanopore cDNA kit (e.g. PCS114), for orienting the reads with pychopper; required with '
                             '--platform ont-cdna unless --reads-oriented')
    parser.add_argument('--reads-oriented', action='store_true',
                        help='With --platform ont-cdna: the reads are already oriented (e.g. by pychopper)')
    parser.add_argument('--minimap2-preset', default=None,
                        choices=['map-ont', 'map-hifi', 'map-pb', 'splice', 'sr'],
                        help='minimap2 preset (default: map-hifi for --platform pacbio, otherwise map-ont)')
    parser.add_argument('--force-remap', action='store_true',
                        help='Re-align reads even if results from a previous run exist')
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose logging')
    return parser


def _validate_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject bad inputs before the (long) alignment and feature extraction start."""
    if len(args.gtf_files) != len(args.fastq_files):
        parser.error("Number of GTF files must match number of FASTQ files")
    if args.train_model and not args.positive_gtf:
        parser.error("--positive-gtf is required when --train-model is enabled")
    problems = [file_problem(path, "GTF") for path in args.gtf_files]
    problems += [reads_problem(path) for path in args.fastq_files]
    problems += [genome_problem(args.genome_fasta), label_problem(args.label), output_dir_problem(args.output_dir),
                 cdna_problem(args.platform, args.cdna_kit, args.reads_oriented, args.fastq_files)]
    if args.positive_gtf:
        problems.append(file_problem(args.positive_gtf, "positive GTF"))
    for problem in problems:
        if problem:
            parser.error(problem)
    intermediate = (Path(args.output_dir) / "intermediate").resolve()
    for path in [*args.gtf_files, *args.fastq_files, args.genome_fasta, *([args.positive_gtf] if args.positive_gtf else [])]:
        if intermediate in Path(path).resolve().parents:
            parser.error(f"{path} is inside {intermediate}, where lamp-train writes its own files; move it elsewhere")
    if args.threads < 1:
        parser.error(f"--threads must be >= 1, got {args.threads}")
    if args.n_bags < 1:
        parser.error(f"--n-bags must be >= 1, got {args.n_bags}")
    if not 0.0 < args.overlap_threshold <= 1.0:
        parser.error(f"--overlap-threshold must lie in (0, 1], got {args.overlap_threshold}")
    try:
        resolve_sample_ids(args.gtf_files, args.sample_ids)
    except ValueError as error:
        parser.error(str(error))
    for option, value in (("--met-cutoff", args.met_cutoff), ("--set-cutoff", args.set_cutoff)):
        if value is not None and not 0.0 < value < 1.0:
            parser.error(f"{option} must lie between 0 and 1, got {value}")
    assembled = set().union(*(gtf_chromosomes(path) for path in args.gtf_files))
    unknown = sorted(set(args.exclude_chromosomes) - assembled, key=natural_sort_key)
    if unknown:
        parser.error(f"--exclude-chromosomes: {', '.join(unknown)} not found in the assemblies (they use e.g. "
                     f"{', '.join(sorted(assembled, key=natural_sort_key)[:3]) or 'none'})")
    if args.train_model:
        positive = gtf_chromosomes(args.positive_gtf)
        if not positive & assembled:
            parser.error("no chromosome names are shared between --positive-gtf (e.g. "
                         f"{', '.join(sorted(positive, key=natural_sort_key)[:3]) or 'none'}) and the assemblies (e.g. "
                         f"{', '.join(sorted(assembled, key=natural_sort_key)[:3]) or 'none'}); use the same naming")
        counts = count_gtf_transcripts(args.positive_gtf)
        if not any(counts.values()):
            parser.error("no transcripts read from --positive-gtf (LAMP reads exon lines with a transcript_id "
                         "attribute); if it is GFF3, convert it to GTF, e.g. with `gffread -T`")
        for kind in ("single-exon", "multi-exon"):
            if counts[kind.replace("-", "_")] == 0:
                parser.error(f"--positive-gtf has no {kind} transcripts (exon lines with a transcript_id); LAMP trains "
                             f"a separate {kind} model, so include trusted {kind} transcripts"
                             + (". Note that GENCODE gives single-exon transcripts no transcript_support_level, so "
                                "a TSL filter removes all of them" if kind == "single-exon" else ""))
    if shutil.which("minimap2") is None:
        parser.error("minimap2 was not found on PATH; install it (e.g. `conda install -c bioconda minimap2`)")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    _validate_arguments(parser, args)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(args.output_dir) / "run_model_training.log"
    configure_cli_logging(log_file, verbose=args.verbose, stream=sys.stdout)
    warnings.filterwarnings("ignore")  # keep CLI output free of third-party warnings
    logger.info(f"lamp-train {__version__}: {shlex.join(['lamp-train', *sys.argv[1:]])}")
    if args.threads > available_cpus():
        logger.warning(f"--threads {args.threads} exceeds the {available_cpus()} CPUs available to this run; "
                       "this slows it down")

    pipeline = ModelTrainingPipeline(
        gtf_files=args.gtf_files,
        fastq_files=args.fastq_files,
        genome_fasta=args.genome_fasta,
        output_dir=args.output_dir,
        sample_ids=args.sample_ids,
        threads=args.threads,
        minimap2_preset=args.minimap2_preset,
        platform=args.platform,
        cdna_kit=args.cdna_kit,
        reads_oriented=args.reads_oriented,
        label=args.label,
        force_remap=args.force_remap,
        train_model=args.train_model,
        positive_gtf=args.positive_gtf,
        overlap_threshold=args.overlap_threshold,
        met_cutoff=args.met_cutoff,
        set_cutoff=args.set_cutoff,
        n_bags=args.n_bags,
        exclude_chromosomes=args.exclude_chromosomes,
    )

    try:
        pipeline.run_full_pipeline()
    except KeyboardInterrupt:
        logger.error("Interrupted")
        sys.exit(130)
    except Exception as exc:
        logger.error(f"Pipeline execution failed: {exc} (details in {log_file})", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
