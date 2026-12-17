"""
Transcript FASTA generation and read mapping.

Builds a FASTA of the merged candidate transcripts, indexes it with minimap2 and streams minimap2 PAF
output into per-transcript read metrics.
"""

import gzip
import hashlib
import logging
import os
import subprocess
import tempfile
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

from Bio import SeqIO
from Bio.Seq import Seq

# Import from common package
from lamp.common.types import ExonInfo, MergedTranscriptInfo
from lamp.common.utils import check_pickle_md5, load_pickle
from lamp.feature_extraction.extraction import (
    StreamingAlignmentResult,
    StreamingSampleStats,
    extract_boundary_junctions,
    initialize_transcript_stats,
    merge_transcript_stats,
    process_paf_records_parallel,
)

logger = logging.getLogger(__name__)

# Constants
def default_sample_names(fastq_files: List[str]) -> List[str]:
    """Sample names from FASTQ file names (text before the first dot), made unique by position if needed."""
    names = [os.path.basename(path).split('.')[0] for path in fastq_files]
    if len(set(names)) < len(names):
        names = [f"{name}_{i + 1}" for i, name in enumerate(names)]
    return names


ORIENTATION_CHECK_READS = 1000  # reads per sample checked for orientation before mapping
REVERSE_STRAND_WARNING = 0.2    # warn if more than this share of them align against the transcript strand
LOW_ALIGNED_WARNING = 0.1       # warn if less than this share of them align at all


def _first_reads(path: str, n_reads: int) -> Iterator[Tuple[str, str]]:
    """(name, sequence) of the first reads of a FASTQ or FASTA file, plain or gzip-compressed."""
    with open(path, "rb") as handle:
        compressed = handle.read(2) == b"\x1f\x8b"
    with (gzip.open(path, "rt") if compressed else open(path)) as handle:
        first = handle.readline()
        if first.startswith("@"):
            lines = [first] + [handle.readline() for _ in range(4 * n_reads - 1)]
            for i in range(0, len(lines) - 3, 4):
                if lines[i].startswith("@") and lines[i + 1].strip():
                    yield lines[i][1:].split()[0], lines[i + 1].strip()
        elif first.startswith(">"):
            name, sequence, count = first[1:].split()[0], [], 0
            for line in handle:
                if line.startswith(">"):
                    yield name, "".join(sequence)
                    count += 1
                    if count >= n_reads:
                        return
                    name, sequence = line[1:].split()[0], []
                else:
                    sequence.append(line.strip())
            yield name, "".join(sequence)


DEFAULT_MAX_PARALLEL_JOBS = 3
THREADS_PER_PARALLEL_JOB = 8  # a second concurrent minimap2 job is started only per 8 threads available


class MappingThreads(NamedTuple):
    parallel_jobs: int
    minimap2_threads: int
    parser_workers: int


def allocate_mapping_threads(total_threads: int,
                             max_parallel_jobs: int = DEFAULT_MAX_PARALLEL_JOBS) -> MappingThreads:
    """Split ``total_threads`` over concurrent minimap2 jobs and their PAF parser workers.

    Per job: minimap2 threads + parser processes, plus the coordinating parent process when parsing is
    not inline. The total over all jobs never exceeds ``total_threads`` (minimum: one minimap2 thread and
    one inline parser, so ``total_threads=1`` uses 2). Parsing stays inline below 12 threads per job.
    """
    if total_threads < 1:
        raise ValueError(f"total_threads must be >= 1, got {total_threads}")
    parallel_jobs = max(1, min(max_parallel_jobs, total_threads // THREADS_PER_PARALLEL_JOB))
    budget = total_threads // parallel_jobs
    parser_workers = 1 if budget < 12 else min(4, budget // 6)
    coordinator = 1 if parser_workers > 1 else 0
    return MappingThreads(parallel_jobs, max(1, budget - parser_workers - coordinator), parser_workers)
MINIMAP2_FLAGS = ['--secondary=no', '--for-only']

# ============================================================================
# Transcript Sequence Extractor
# ============================================================================

class TranscriptSequenceExtractor:
    """Extract transcript sequences from genome FASTA"""
    
    def __init__(self, genome_fasta: str):
        """
        Initialize with genome FASTA file
        
        Args:
            genome_fasta: Path to genome FASTA file
        """
        self.genome_fasta = genome_fasta
        self._load_genome()
    
    def _load_genome(self):
        """Load genome sequences into memory"""
        logger.info(f"Loading genome from {self.genome_fasta}")
        self.genome_dict = {}
        for record in SeqIO.parse(self.genome_fasta, "fasta"):
            self.genome_dict[record.id] = record.seq
        logger.info(f"Loaded {len(self.genome_dict)} chromosomes/contigs")
    
    def _extract_exon_sequences(self, chr_seq: Seq, exons: List[ExonInfo]) -> str:
        """Extract and concatenate exon sequences from chromosome."""
        sorted_exons = sorted(exons, key=lambda x: x.start)
        # Convert 1-based to 0-based indexing
        return "".join(str(chr_seq[exon.start-1:exon.end]) for exon in sorted_exons)
    
    def extract_transcript_sequence(self, transcript_info: MergedTranscriptInfo) -> str:
        """
        Extract transcript sequence by concatenating exon sequences

        Args:
            transcript_info: MergedTranscriptInfo object

        Returns:
            Transcript sequence as string
        """
        if transcript_info.chromosome not in self.genome_dict:
            return ""

        chr_seq = self.genome_dict[transcript_info.chromosome]
        transcript_seq = self._extract_exon_sequences(chr_seq, transcript_info.exons)
        if len(transcript_seq) != sum(exon.end - exon.start + 1 for exon in transcript_info.exons):
            return ""  # an exon extends past the end of the chromosome

        # Reverse complement if on negative strand
        if transcript_info.strand == '-':
            transcript_seq = str(Seq(transcript_seq).reverse_complement())

        return transcript_seq

    def _create_fasta_entry(self, transcript_id: str, transcript_info: MergedTranscriptInfo, 
                           is_single_exon: bool = False) -> Optional[str]:
        """Create a FASTA entry for a transcript (None if its sequence is empty)."""
        sequence = self.extract_transcript_sequence(transcript_info)
        if not sequence:
            return None
        
        metadata = f"chromosome={transcript_info.chromosome} strand={transcript_info.strand}"
        if is_single_exon:
            metadata += " single_exon=True"
        else:
            metadata += f" exons={len(transcript_info.exons)}"
        
        return f">{transcript_id} {metadata}\n{sequence}"
    
    def _report_skipped(self, kept: int, missing_chromosomes: Counter, past_end: int) -> None:
        """One summary of candidates without genome sequence; an error if none has any."""
        problems = []
        if missing_chromosomes:
            examples = ", ".join(chrom for chrom, _ in missing_chromosomes.most_common(3))
            genome_examples = ", ".join(list(self.genome_dict)[:3])
            problems.append(f"{sum(missing_chromosomes.values())} on chromosomes absent from the genome (e.g. "
                            f"{examples}; the genome has e.g. {genome_examples}); the GTF files and the genome must "
                            "use the same chromosome names")
        if past_end:
            problems.append(f"{past_end} with exons past the end of their chromosome (is this the genome the "
                            "assemblies were made with?)")
        if not problems:
            return
        message = "; ".join(problems)
        if kept == 0:
            raise ValueError(f"No candidate transcript could be read from the genome: {message}")
        logger.warning(f"Skipped candidate transcripts without genome sequence: {message}")

    def generate_fasta(self, 
                      multi_exon_transcripts: Dict[str, MergedTranscriptInfo],
                      single_exon_transcripts: Dict[str, MergedTranscriptInfo],
                      output_fasta: str) -> Tuple[str, str]:
        """
        Build FASTA content for all transcripts
        
        Args:
            multi_exon_transcripts: Dictionary of multi-exon transcripts
            single_exon_transcripts: Dictionary of single-exon transcripts
            output_fasta: Output FASTA file path
            
        Returns:
            Tuple of (MD5 hash, FASTA content)
        """
        logger.info(f"Generating transcript FASTA: {output_fasta}")
        
        sequences = []
        missing_chromosomes, past_end = Counter(), 0
        for transcripts, single_exon in ((multi_exon_transcripts, False), (single_exon_transcripts, True)):
            for tid, tinfo in transcripts.items():
                entry = self._create_fasta_entry(tid, tinfo, is_single_exon=single_exon)
                if entry:
                    sequences.append(entry)
                elif tinfo.chromosome not in self.genome_dict:
                    missing_chromosomes[tinfo.chromosome] += 1
                else:
                    past_end += 1
        self._report_skipped(len(sequences), missing_chromosomes, past_end)

        fasta_content = "\n".join(sequences)
        md5_hash = hashlib.md5(fasta_content.encode()).hexdigest()
        
        logger.info(f"Generated {len(sequences)} transcript sequences")
        return md5_hash, fasta_content

# ============================================================================
# Read Mapper using Minimap2 with MD5 tracking
# ============================================================================

class Minimap2Mapper:
    """Map reads to transcripts using minimap2 with MD5 completion tracking"""
    
    def __init__(self, minimap2_path: str = "minimap2", threads: int = 8):
        """
        Initialize mapper
        
        Args:
            minimap2_path: Path to minimap2 executable
            threads: Number of threads to use per minimap2 job
        """
        self.minimap2_path = minimap2_path
        self.threads = threads
        self.parser_workers = 1
        self.paf_batch_size = 5000
        self._running = set()
        self._running_lock = threading.Lock()
        self._stopping = False
        self._check_minimap2()

    def first_read_alignments(self, transcript_index: str, fastq_files: List[str], preset: str, threads: int,
                              n_reads: int = ORIENTATION_CHECK_READS) -> List[Optional[Dict[str, int]]]:
        """Per file, of its first reads: how many were checked, aligned, and aligned to the reverse strand of the
        transcripts (None if the check failed). One minimap2 run, so the index is loaded once."""
        checked = Counter()
        with tempfile.TemporaryDirectory() as tmp:
            reads = Path(tmp) / "first_reads.fa"
            with open(reads, "w") as out:
                for i, path in enumerate(fastq_files):
                    for name, sequence in _first_reads(path, n_reads):
                        out.write(f">{i}:{name}\n{sequence}\n")
                        checked[i] += 1
            result = subprocess.run([self.minimap2_path, "-x", preset, "-t", str(threads), "--secondary=no",
                                     transcript_index, str(reads)], capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning("Could not check the alignment of the first reads")
            return [None] * len(fastq_files)
        best = {}
        for line in result.stdout.splitlines():
            fields = line.split("\t", 6)
            if len(fields) > 5:
                best.setdefault(fields[0], fields[4])  # first record of a read = its primary alignment
        strands = defaultdict(Counter)
        for name, strand in best.items():
            strands[int(name.split(":", 1)[0])][strand] += 1
        return [{"checked": checked[i], "aligned": sum(strands[i].values()), "reverse": strands[i]["-"]}
                for i in range(len(fastq_files))]

    def terminate_running(self) -> None:
        """Stop the minimap2 processes still running (on interrupt); no new one starts afterwards."""
        with self._running_lock:
            self._stopping = True
            processes = list(self._running)
        for process in processes:
            if process.poll() is None:
                process.terminate()
    
    def _check_minimap2(self):
        """Check if minimap2 is available"""
        try:
            result = subprocess.run([self.minimap2_path, "--version"], 
                                  capture_output=True, text=True)
            logger.info(f"Using minimap2 version: {result.stdout.strip()}")
        except FileNotFoundError:
            logger.error(f"minimap2 not found at {self.minimap2_path}")
            raise RuntimeError("minimap2 is required but not found")
    
    def create_index(self, transcript_fasta: str, preset: str = "map-ont", threads: Optional[int] = None) -> str:
        """
        Create minimap2 index for transcriptome (much faster for multiple samples)
        
        Args:
            transcript_fasta: Path to transcript FASTA
            preset: Minimap2 preset
            threads: Threads for index building (default: self.threads)
            
        Returns:
            Path to index file (.mmi)
        """
        index_file = f"{transcript_fasta}.mmi"
        
        # Check if index already exists and is newer than FASTA
        if os.path.exists(index_file):
            fasta_mtime = os.path.getmtime(transcript_fasta)
            index_mtime = os.path.getmtime(index_file)
            if index_mtime > fasta_mtime:
                logger.info(f"Using existing minimap2 index: {index_file}")
                return index_file
        
        logger.info(f"Creating minimap2 index for {transcript_fasta}...")
        partial_index = f"{index_file}.partial"  # renamed when complete: an interrupted build leaves no index
        cmd = [
            self.minimap2_path,
            "-x", preset,
            "-t", str(threads or self.threads),
            "-d", partial_index,
            transcript_fasta
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            Path(partial_index).unlink(missing_ok=True)
            logger.error(f"Index creation failed: {e.stderr}")
            raise RuntimeError(f"Failed to create minimap2 index: {e}") from e
        os.replace(partial_index, index_file)
        logger.info(f"Index created successfully: {index_file}")
        return index_file
    
    def _build_paf_minimap2_cmd(self, preset: str, transcript_index: str, fastq_file: str) -> List[str]:
        """Build the minimap2 PAF command (``-c`` adds the CIGAR used for indel features)."""
        return [
            self.minimap2_path, "-x", preset, "-c", "-t", str(self.threads),
            *MINIMAP2_FLAGS, transcript_index, fastq_file
        ]

    def map_reads_to_stats(self,
                           transcript_index: str,
                           fastq_file: str,
                           sample_stats: Dict,
                           boundary_junc_ref: Dict,
                           preset: str = "map-ont",
                           sample_name: Optional[str] = None) -> StreamingSampleStats:
        """
        Map reads to transcripts and extract features directly from streamed PAF.

        minimap2 is run with ``-c``: the ``cg`` tag provides internal indel operations, the standard PAF
        columns provide read length, query/target coordinates (terminal clipping) and MAPQ, and ``NM``
        provides the mismatch numerator.
        """
        sample_name = sample_name or default_sample_names([fastq_file])[0]
        minimap2_cmd = self._build_paf_minimap2_cmd(preset, transcript_index, fastq_file)

        logger.info(f"  Running: {' '.join(minimap2_cmd)}")
        logger.info("  Pipeline: minimap2 PAF stdout -> in-memory feature extraction")

        with tempfile.TemporaryFile(mode="w+t") as stderr_file:
            with self._running_lock:  # started under the lock, so terminate_running() cannot miss it
                if self._stopping:
                    raise RuntimeError(f"mapping was stopped before {sample_name} started")
                process = subprocess.Popen(
                    minimap2_cmd,
                    stdout=subprocess.PIPE,
                    stderr=stderr_file,
                    text=True,
                    bufsize=1,
                )
                self._running.add(process)

            try:
                processed_reads = process_paf_records_parallel(
                    process.stdout,
                    sample_name,
                    sample_stats,
                    boundary_junc_ref,
                    max_workers=self.parser_workers,
                    batch_size=self.paf_batch_size,
                )
            finally:
                if process.stdout:
                    process.stdout.close()

            returncode = process.wait()
            with self._running_lock:
                self._running.discard(process)
            stderr_file.seek(0)
            minimap2_stderr = stderr_file.read()

        if returncode < 0:  # stopped by a signal (Ctrl-C, or terminated after another sample failed)
            raise RuntimeError(f"minimap2 for {sample_name} was stopped (signal {-returncode})")
        if returncode != 0:
            logger.error(f"  {sample_name}: Minimap2 failed: {minimap2_stderr}")
            raise RuntimeError(f"Minimap2 failed for {sample_name}")

        logger.info(f"  {sample_name}: Streamed and processed {processed_reads:,} alignments")
        return StreamingSampleStats(sample_name=sample_name, stats=sample_stats, processed_reads=processed_reads)

# ============================================================================
# Main Pipeline Controller
# ============================================================================

class MappingToTranscriptome:
    """Main pipeline for transcript generation and read mapping"""
    
    def __init__(self, 
                 genome_fasta: str,
                 intermediate_dir: str = ".",
                 total_threads: int = os.cpu_count() or 1,
                 minimap2_preset: str = "map-ont",
                 max_parallel_jobs: int = DEFAULT_MAX_PARALLEL_JOBS,
                 resume: bool = False,
                 orientation_hint: str = "orient the reads first"):
        """
        Initialize pipeline
        
        Args:
            genome_fasta: Path to genome FASTA file
            intermediate_dir: Directory for intermediate files
            total_threads: Total number of threads available
            minimap2_preset: Minimap2 preset (map-ont for Nanopore, sr for Illumina)
            max_parallel_jobs: Maximum number of concurrent minimap2 jobs
            resume: If True, skip FASTA generation if MD5 matches
        """
        self.genome_fasta = genome_fasta
        self.intermediate_dir = Path(intermediate_dir)
        self.intermediate_dir.mkdir(exist_ok=True, parents=True)
        self.resume = resume
        self.total_threads = total_threads
        self.orientation_hint = orientation_hint

        plan = allocate_mapping_threads(total_threads, max_parallel_jobs)
        self.parallel_jobs = plan.parallel_jobs
        self.threads_per_job = plan.minimap2_threads
        self.parser_workers_per_job = plan.parser_workers
        
        self.extractor = TranscriptSequenceExtractor(genome_fasta)
        self.mapper = Minimap2Mapper(threads=self.threads_per_job)
        self.mapper.parser_workers = self.parser_workers_per_job
        self.minimap2_preset = minimap2_preset
        
        # Paths for intermediate files
        self.transcript_fasta = self.intermediate_dir / "transcripts.fasta"
        self.fasta_hash_file = self.intermediate_dir / ".transcripts.fasta.md5"
        
        self._log_initialization(total_threads, max_parallel_jobs)
    
    def _log_initialization(self, total_threads: int, max_parallel_jobs: int):
        """Log pipeline initialization details."""
        logger.info("Pipeline initialized:")
        logger.info(f"  Total threads available: {total_threads}")
        logger.info(f"  Threads per minimap2 job: {self.threads_per_job}")
        logger.info(f"  PAF parser workers per job: {self.parser_workers_per_job}")
        logger.info(f"  Parallel mapping jobs: {self.parallel_jobs} (max: {max_parallel_jobs})")
        busy = self.threads_per_job + self.parser_workers_per_job + (1 if self.parser_workers_per_job > 1 else 0)
        logger.info(f"  Total CPU usage: up to {busy * self.parallel_jobs} cores")
        logger.info("  Alignment output: streamed PAF")
    
    def _check_fasta_changed(self, new_hash: str) -> bool:
        """
        Check if FASTA has changed by comparing MD5 hashes
        
        Args:
            new_hash: MD5 hash of new FASTA content
            
        Returns:
            True if FASTA has changed or doesn't exist
        """
        if not self.transcript_fasta.exists():
            return True
        
        if not self.fasta_hash_file.exists():
            return True
        
        try:
            with open(self.fasta_hash_file, 'r') as f:
                old_hash = f.read().strip()
            return old_hash != new_hash
        except Exception:
            return True
    
    def _save_fasta_and_hash(self, hash_value: str, fasta_content: str):
        """Save FASTA content and its MD5 hash."""
        with open(self.fasta_hash_file, 'w') as f:
            f.write(hash_value)
        with open(self.transcript_fasta, 'w') as f:
            f.write(fasta_content)
        logger.info("FASTA file written")
        
    
    def _load_cached_streamed_metrics(self, sample_names: List[str]) -> StreamingAlignmentResult:
        """Load cached read metrics when resume mode can skip streaming alignment."""
        reads_info_pickle = self.intermediate_dir / "reads_info.pkl"
        boundary_junction_pickle = self.intermediate_dir / "boundary_junction.pkl"

        if not check_pickle_md5(str(reads_info_pickle)) or not check_pickle_md5(str(boundary_junction_pickle)):
            return None

        reads_info = load_pickle(str(reads_info_pickle))
        boundary_junc_ref = load_pickle(str(boundary_junction_pickle))
        total_reads = sum(len(stats.reads) for stats in reads_info.values())
        logger.info("Resume mode: loaded cached streamed read metrics")
        return StreamingAlignmentResult(sample_names, reads_info, boundary_junc_ref, total_reads)

    def _map_reads_batch_streaming(self,
                                  fastq_files: List[str],
                                  sample_names: List[str],
                                  transcript_index: str,
                                  multi_exon_transcripts: Dict[str, MergedTranscriptInfo],
                                  single_exon_transcripts: Dict[str, MergedTranscriptInfo],
                                  boundary_junc_ref: Dict) -> StreamingAlignmentResult:
        """Map FASTQ files in parallel and merge PAF-derived stats in memory."""
        global_stats = initialize_transcript_stats(multi_exon_transcripts, single_exon_transcripts)

        logger.info(f"Streaming {len(fastq_files)} samples in parallel ({self.parallel_jobs} workers)")
        total_reads = 0

        with ThreadPoolExecutor(max_workers=self.parallel_jobs) as executor:
            future_to_sample = {}
            for fastq_path, sample_name in zip(fastq_files, sample_names):
                sample_stats = initialize_transcript_stats(multi_exon_transcripts, single_exon_transcripts)
                future = executor.submit(
                    self.mapper.map_reads_to_stats,
                    transcript_index,
                    fastq_path,
                    sample_stats,
                    boundary_junc_ref,
                    self.minimap2_preset,
                    sample_name,
                )
                future_to_sample[future] = sample_name

            try:
                for future in as_completed(future_to_sample):
                    sample_name = future_to_sample[future]
                    try:
                        streamed_sample = future.result()
                    except Exception as e:
                        logger.error(f"✗ {sample_name} streaming error: {e}")
                        raise
                    merge_transcript_stats(global_stats, streamed_sample.stats)
                    total_reads += streamed_sample.processed_reads
                    logger.info(f"✓ {sample_name} streaming completed: {streamed_sample.processed_reads:,} alignments")
                    if streamed_sample.processed_reads == 0:
                        logger.warning(f"{sample_name}: no reads aligned to the merged transcripts; check its FASTQ "
                                       "file and --minimap2-preset")
            except BaseException:  # failure or Ctrl-C: do not start queued samples, stop the running ones
                executor.shutdown(wait=False, cancel_futures=True)
                self.mapper.terminate_running()
                raise

        if total_reads == 0:
            raise ValueError("No reads aligned to the merged transcripts in any sample; check --fastq-files and "
                             "--minimap2-preset")
        logger.info(f"Streaming alignment complete: {total_reads:,} alignments processed")
        return StreamingAlignmentResult(sample_names, global_stats, boundary_junc_ref, total_reads)
    
    def run(self,
            multi_exon_transcripts: Dict[str, MergedTranscriptInfo],
            single_exon_transcripts: Dict[str, MergedTranscriptInfo],
            fastq_files: List[str],
            force_remap: bool = False,
            sample_ids: Optional[List[str]] = None) -> StreamingAlignmentResult:
        """
        Run the complete pipeline with parallel mapping and streamed extraction.
        
        Args:
            multi_exon_transcripts: Dictionary of multi-exon transcripts
            single_exon_transcripts: Dictionary of single-exon transcripts
            fastq_files: List of FASTQ file paths (raw, unfiltered)
            force_remap: Force remapping even if cached streamed metrics exist
            sample_ids: One ID per FASTQ, used to count supporting samples (default: from the file names)

        Returns:
            StreamingAlignmentResult with extracted read metrics
        """
        logger.info("-" * 60)
        logger.info("Starting Mapping to Collapsed Transcripts Pipeline")
        logger.info("-" * 60)
        logger.info(f"Samples to process: {len(fastq_files)}")
        sample_names = list(sample_ids) if sample_ids is not None else default_sample_names(fastq_files)
        if len(sample_names) != len(fastq_files) or len(set(sample_names)) != len(sample_names):
            raise ValueError("sample IDs must be unique, one per FASTQ file")
        
        # Step 1: Generate transcript FASTA
        logger.info("-" * 60)
        logger.info("Generating Transcript FASTA")
        logger.info("-" * 60)
        
        # Try to skip FASTA generation if resume mode and FASTA exists
        fasta_changed = True
        if self.resume and self.transcript_fasta.exists():
            try:
                # Calculate current FASTA MD5
                with open(self.transcript_fasta, 'r') as f:
                    current_content = f.read()
                current_hash = hashlib.md5(current_content.encode()).hexdigest()
                
                # Check whether the FASTA changed since the last run
                fasta_changed = self._check_fasta_changed(current_hash)
                
                if not fasta_changed:
                    logger.info("Resume mode: FASTA intact, skipping generation")
                    new_hash = current_hash
                else:
                    logger.info("Resume mode: FASTA disrupted, regenerating")
            except Exception as e:
                logger.info(f"Resume mode: Cannot verify FASTA ({e}), regenerating")
        
        # Generate FASTA if needed
        if fasta_changed:
            new_hash, fasta_content = self.extractor.generate_fasta(
                multi_exon_transcripts,
                single_exon_transcripts,
                str(self.transcript_fasta)
            )

            self._save_fasta_and_hash(new_hash, fasta_content)
        
        # Step 1.5: Create minimap2 index
        logger.info("-" * 60)
        logger.info("Creating Minimap2 Index")
        logger.info("-" * 60)
        transcript_index = self.mapper.create_index(str(self.transcript_fasta), self.minimap2_preset,
                                                    threads=self.total_threads)
        logger.info("Index ready - this will accelerate all mappings")
        
        if self.resume and not force_remap and not fasta_changed:
            cached_result = self._load_cached_streamed_metrics(sample_names)
            if cached_result is not None:
                self._log_streaming_completion_summary(cached_result)
                return cached_result

        self._check_read_orientation(transcript_index, fastq_files, sample_names)

        logger.info("-" * 60)
        logger.info("Parallel Read Mapping and Streaming Extraction")
        logger.info("-" * 60)
        boundary_junc_ref = extract_boundary_junctions(multi_exon_transcripts) if multi_exon_transcripts else {}
        streamed_result = self._map_reads_batch_streaming(
            fastq_files,
            sample_names,
            transcript_index,
            multi_exon_transcripts,
            single_exon_transcripts,
            boundary_junc_ref,
        )

        self._invalidate_downstream_markers()
        self._log_streaming_completion_summary(streamed_result)
        return streamed_result
    
    def _check_read_orientation(self, transcript_index: str, fastq_files: List[str], sample_names: List[str]) -> None:
        """Warn about samples whose first reads hardly align, or align against the transcript strand (only forward
        alignments are used)."""
        checks = self.mapper.first_read_alignments(transcript_index, fastq_files, self.minimap2_preset,
                                                   self.total_threads)
        for sample_name, check in zip(sample_names, checks):
            if not check or not check["checked"]:
                continue
            aligned = check["aligned"] / check["checked"]
            if aligned < LOW_ALIGNED_WARNING:
                logger.warning(f"{sample_name}: only {aligned:.0%} of the first reads align to the merged transcripts; "
                               "check that --platform (or --minimap2-preset) fits the reads and that the reads belong "
                               f"to these assemblies. If they are unoriented: {self.orientation_hint}")
            elif check["reverse"] / check["aligned"] > REVERSE_STRAND_WARNING:
                logger.warning(f"{sample_name}: {check['reverse'] / check['aligned']:.0%} of the first reads align to "
                               "the reverse strand of the transcripts, but LAMP uses reads in transcript orientation "
                               f"only: {self.orientation_hint}")

    def _invalidate_downstream_markers(self):
        """Remove downstream processing markers to trigger re-processing."""
        markers = [".reads_info.pkl.md5", ".met_feature.pkl.md5", ".set_feature.pkl.md5"]
        for marker in markers:
            marker_path = self.intermediate_dir / marker
            if marker_path.exists():
                marker_path.unlink()
    
    def _log_streaming_completion_summary(self, streamed_result: StreamingAlignmentResult):
        """Log final streaming pipeline completion summary."""
        logger.info("PIPELINE COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Successfully processed {len(streamed_result)} samples")
        logger.info(f"Total streamed alignments processed: {streamed_result.total_reads:,}")
        logger.info(f"Output directory: {self.intermediate_dir}")
        logger.info("Output format: In-memory PAF-derived read metrics")
