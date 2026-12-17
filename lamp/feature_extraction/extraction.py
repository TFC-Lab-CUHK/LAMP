"""
Streaming read feature extraction from minimap2 PAF records.

This module converts minimap2 PAF rows into ReadInfo objects and transcript
support statistics consumed by downstream feature processors.
"""

import concurrent.futures
import logging
import multiprocessing as mp
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from lamp.common.constants import DEFAULT_LARGE_INDEL_THRESHOLD
from lamp.common.types import JunctionBounds, ReadInfo, StreamingTranscriptStats
from lamp.common.utils import safe_divide, save_pickle

logger = logging.getLogger(__name__)

CIGAR_PATTERN = re.compile(r"(\d+)([MIDNSHP=X])")
# SAM CIGAR operations; the code of each operation is its index (M=0, I=1, D=2, ...)
CIGAR_CHAR_TO_CODE = {op: code for code, op in enumerate("MIDNSHP=X")}
CIGAR_INSERTION, CIGAR_DELETION = CIGAR_CHAR_TO_CODE["I"], CIGAR_CHAR_TO_CODE["D"]


class StreamingAlignmentResult(dict):
    """Streamed alignment results: per-transcript read metrics, junction bounds and read count.

    Keys are the sample names, so ``len()`` gives the number of samples.
    """

    def __init__(self,
                 sample_names: Iterable[str],
                 reads_info: Dict[str, StreamingTranscriptStats],
                 boundary_junc_ref: Dict[str, JunctionBounds],
                 total_reads: int = 0):
        super().__init__((sample_name, []) for sample_name in sample_names)
        self.reads_info = reads_info
        self.boundary_junc_ref = boundary_junc_ref
        self.total_reads = total_reads


@dataclass(frozen=True)
class StreamingSampleStats:
    """Per-sample stats produced while consuming one minimap2 PAF stream."""

    sample_name: str
    stats: Dict[str, StreamingTranscriptStats]
    processed_reads: int

# ============== Helper Functions ==============

def calculate_large_indel_stats(cigartuples: List[Tuple[int, int]]) -> Tuple[int, int, bool, float]:
    """Calculate statistics for large internal indels from CIGAR tuples"""
    if not cigartuples or len(cigartuples) <= 2:
        return 0, 0, False, 0.0

    num_internal_indel = 0
    num_large_internal_indel = 0

    # Only internal indels are counted; terminal operations are excluded
    for op, length in cigartuples[1:-1]:
        if op in (CIGAR_INSERTION, CIGAR_DELETION):
            num_internal_indel += 1
            if length > DEFAULT_LARGE_INDEL_THRESHOLD:
                num_large_internal_indel += 1

    large_indel_frac = safe_divide(num_large_internal_indel, num_internal_indel)
    has_large_internal_indel = num_large_internal_indel > 0

    return num_internal_indel, num_large_internal_indel, has_large_internal_indel, large_indel_frac


# ============== Build Junction Reference ==============

def extract_boundary_junctions(multi_exon_transcripts: Dict) -> Dict[str, JunctionBounds]:
    """Extract boundary junction positions at transcript edges for full-length read detection"""
    boundary_junc_ref = {}
    
    for transcript_id, transcript_info in multi_exon_transcripts.items():
        sorted_exons = sorted(transcript_info.exons, key=lambda x: x.start)
        if transcript_info.strand != '+':
            sorted_exons = list(reversed(sorted_exons))
        
        # First exon junction
        first_exon = sorted_exons[0]
        left_genomic_pos = first_exon.end if transcript_info.strand == '+' else sorted_exons[-1].end
        left_transcript_pos = first_exon.end - first_exon.start + 1
        
        # Last exon junction
        last_exon = sorted_exons[-1]
        right_genomic_pos = last_exon.start if transcript_info.strand == '+' else sorted_exons[0].start
        
        # Calculate transcript position for last exon
        transcript_pos = sum(exon.end - exon.start + 1 for exon in sorted_exons)
        right_transcript_pos = transcript_pos - (last_exon.end - last_exon.start)

        boundary_junc_ref[transcript_id] = JunctionBounds(
            transcript_id=transcript_id,
            left_genomic_pos=left_genomic_pos,
            right_genomic_pos=right_genomic_pos,
            left_transcript_pos=left_transcript_pos,
            right_transcript_pos=right_transcript_pos
        )
    
    return boundary_junc_ref

def parse_cigar(cigar: str) -> List[Tuple[int, int]]:
    """Parse a PAF CIGAR tag into SAM-compatible operation tuples."""
    if not cigar or cigar == "*":
        return []

    return [
        (CIGAR_CHAR_TO_CODE[op], int(length))
        for length, op in CIGAR_PATTERN.findall(cigar)
    ]


def _parse_paf_tags(fields: List[str]) -> Dict[str, object]:
    """Parse PAF optional tags into a small dictionary keyed by tag name."""
    tags = {}
    for raw_tag in fields[12:]:
        parts = raw_tag.split(":", 2)
        if len(parts) != 3:
            continue

        tag_name, tag_type, tag_value = parts
        if tag_type == "i":
            try:
                tags[tag_name] = int(tag_value)
            except ValueError:
                continue
        elif tag_type == "f":
            try:
                tags[tag_name] = float(tag_value)
            except ValueError:
                continue
        else:
            tags[tag_name] = tag_value
    return tags


def extract_read_features_from_paf(paf_line: str,
                                   sample_name: str,
                                   boundary_junc: JunctionBounds) -> Optional[ReadInfo]:
    """
    Extract ReadInfo directly from one minimap2 PAF record.

    minimap2 is invoked with ``-c`` so PAF includes the ``cg:Z`` CIGAR tag.
    PAF query coordinates provide terminal clipping, while ``cg:Z`` provides
    internal indel information.
    """
    if isinstance(paf_line, bytes):
        paf_line = paf_line.decode()

    fields = paf_line.rstrip("\n").split("\t")
    if len(fields) < 12:
        raise ValueError(f"Invalid PAF record with {len(fields)} fields")

    read_id = fields[0]
    read_length = int(fields[1])
    query_start = int(fields[2])
    query_end = int(fields[3])
    transcript_id = fields[5]
    target_start = int(fields[7])
    target_end = int(fields[8])
    mapq = float(fields[11])
    tags = _parse_paf_tags(fields)
    record_type = tags.get("tp")
    if record_type is not None and record_type != "P":
        return None

    read_start = target_start + 1
    read_end = target_end

    if boundary_junc is not None:
        if read_start > boundary_junc.left_transcript_pos or read_end < boundary_junc.right_transcript_pos:
            return None

    cigar = tags.get("cg", "")
    cigartuples = parse_cigar(cigar) if isinstance(cigar, str) else []
    clip_5p_length = query_start
    clip_3p_length = max(0, read_length - query_end)

    total_clip = clip_5p_length + clip_3p_length
    aligned_length = max(0, query_end - query_start)
    clip_5p_frac = safe_divide(clip_5p_length, read_length)
    clip_3p_frac = safe_divide(clip_3p_length, read_length)
    clip_frac = safe_divide(total_clip, read_length)
    aligned_frac = safe_divide(aligned_length, read_length)

    num_internal_indel, num_large_internal_indel, has_large_internal_indel, large_internal_indel_frac = (
        calculate_large_indel_stats(cigartuples)
    )

    nm_value = tags.get("NM", 0)
    mismatch_rate = safe_divide(float(nm_value), float(aligned_length)) if isinstance(nm_value, (int, float)) else 0.0

    return ReadInfo(
        read_id=read_id,
        transcript_id=transcript_id,
        sample_name=sample_name,
        read_length=read_length,
        aligned_length=aligned_length,
        read_start=read_start,
        read_end=read_end,
        mapq=mapq,
        is_unique=mapq > 0,
        mismatch_rate=mismatch_rate,
        clip_5p_length=clip_5p_length,
        clip_3p_length=clip_3p_length,
        clip_length=total_clip,
        clip_3p_frac=clip_3p_frac,
        clip_5p_frac=clip_5p_frac,
        clip_frac=clip_frac,
        aligned_frac=aligned_frac,
        has_large_internal_indel=has_large_internal_indel,
        num_internal_indel=num_internal_indel,
        num_large_internal_indel=num_large_internal_indel,
        large_internal_indel_frac=large_internal_indel_frac,
    )


def process_paf_records(paf_records: Iterable[str],
                        sample_name: str,
                        stats: Dict[str, StreamingTranscriptStats],
                        boundary_junc_ref: Dict[str, JunctionBounds]) -> int:
    """Consume PAF records and update transcript stats in place."""
    processed_reads = 0
    seen_read_ids = set()
    for paf_line in paf_records:
        if not paf_line:
            continue
        if isinstance(paf_line, bytes):
            paf_line = paf_line.decode()
        if not paf_line.strip():
            continue

        fields = paf_line.split("\t", 6)
        if len(fields) < 6:
            continue

        read_id = fields[0]
        if read_id in seen_read_ids:
            continue
        seen_read_ids.add(read_id)

        transcript_id = fields[5]
        if transcript_id not in stats:
            continue

        read_info = extract_read_features_from_paf(
            paf_line, sample_name, boundary_junc_ref.get(transcript_id)
        )
        if read_info is None:
            continue

        transcript_stats = stats[transcript_id]
        transcript_stats.reads.append(read_info)
        transcript_stats.samples_with_support.add(sample_name)

        if transcript_stats.is_single_exon:
            if 0 <= read_info.read_start < transcript_stats.length and read_info.read_end > read_info.read_start:
                end_pos = min(read_info.read_end, transcript_stats.length)
                transcript_stats.coverage[read_info.read_start:end_pos] += 1

        processed_reads += 1

    return processed_reads


def _transcript_info_from_stats(stats: Dict[str, StreamingTranscriptStats]) -> Dict:
    """Create a compact, picklable transcript layout from initialized stats."""
    return {
        tid: {
            "length": stat.length,
            "is_single_exon": stat.is_single_exon,
        }
        for tid, stat in stats.items()
    }


def _initialize_transcript_stats_from_info(transcript_info: Dict) -> Dict[str, StreamingTranscriptStats]:
    """Initialize transcript stats from compact transcript layout."""
    return {
        tid: StreamingTranscriptStats(
            transcript_id=tid,
            length=tinfo["length"],
            is_single_exon=tinfo["is_single_exon"],
            coverage=np.zeros(tinfo["length"], dtype=np.uint32) if tinfo["is_single_exon"] else np.array([]),
        )
        for tid, tinfo in transcript_info.items()
    }


class _TouchedStats(dict):
    """Transcript stats created on first use: a batch holds (and returns) only the transcripts its reads touch."""

    def __init__(self, transcript_info: Dict):
        super().__init__()
        self.transcript_info = transcript_info

    def __contains__(self, transcript_id) -> bool:
        return transcript_id in self.transcript_info

    def __missing__(self, transcript_id: str) -> StreamingTranscriptStats:
        info = self.transcript_info[transcript_id]
        stat = StreamingTranscriptStats(
            transcript_id=transcript_id, length=info["length"], is_single_exon=info["is_single_exon"],
            coverage=np.zeros(info["length"], dtype=np.uint32) if info["is_single_exon"] else np.array([]),
        )
        self[transcript_id] = stat
        return stat


_WORKER_LAYOUT: Dict = {}
_WORKER_JUNCTIONS: Dict = {}


def _init_parser_worker(transcript_info: Dict, boundary_junc_ref: Dict[str, JunctionBounds]) -> None:
    """Give a parser process the transcript layout and junction bounds once, not with every batch."""
    global _WORKER_LAYOUT, _WORKER_JUNCTIONS
    _WORKER_LAYOUT, _WORKER_JUNCTIONS = transcript_info, boundary_junc_ref


def _process_paf_record_batch(args) -> Tuple[Dict[str, StreamingTranscriptStats], int]:
    """Worker entry point for parsing a batch of already de-duplicated PAF rows; returns the stats of the
    transcripts the batch touched (a transcript's stats change only when a read is added to it)."""
    paf_lines, sample_name = args
    batch_stats = _TouchedStats(_WORKER_LAYOUT)
    processed = process_paf_records(paf_lines, sample_name, batch_stats, _WORKER_JUNCTIONS)
    return dict(batch_stats), processed


def _get_parser_process_context():
    """Use a non-fork context because parser pools are started from mapping threads."""
    try:
        return mp.get_context("forkserver")
    except ValueError:
        return mp.get_context("spawn")


def process_paf_records_parallel(paf_records: Iterable[str],
                                 sample_name: str,
                                 stats: Dict[str, StreamingTranscriptStats],
                                 boundary_junc_ref: Dict[str, JunctionBounds],
                                 max_workers: int = 1,
                                 batch_size: int = 5000) -> int:
    """
    Consume PAF records, parse accepted rows in parallel batches, and update stats.

    The parent process performs read-level de-duplication before batching so
    later chimeric/supplementary PAF rows stay filtered exactly once globally.
    """
    if max_workers <= 1:
        return process_paf_records(paf_records, sample_name, stats, boundary_junc_ref)

    transcript_info = _transcript_info_from_stats(stats)
    seen_read_ids = set()
    current_batch = []
    pending_futures = []
    max_pending = max_workers * 4
    processed_reads = 0

    process_context = _get_parser_process_context()
    executor_kwargs = {"max_workers": max_workers, "mp_context": process_context,
                       "initializer": _init_parser_worker, "initargs": (transcript_info, boundary_junc_ref)}

    with concurrent.futures.ProcessPoolExecutor(**executor_kwargs) as executor:
        def drain_one_pending_batch():
            batch_stats, batch_count = pending_futures.pop(0).result()
            merge_transcript_stats(stats, batch_stats)
            return batch_count

        for paf_line in paf_records:
            if not paf_line:
                continue
            if isinstance(paf_line, bytes):
                paf_line = paf_line.decode()
            if not paf_line.strip():
                continue

            fields = paf_line.split("\t", 6)
            if len(fields) < 6:
                continue

            read_id = fields[0]
            if read_id in seen_read_ids:
                continue
            seen_read_ids.add(read_id)

            if fields[5] not in stats:
                continue

            current_batch.append(paf_line)
            if len(current_batch) >= batch_size:
                pending_futures.append(
                    executor.submit(_process_paf_record_batch, (current_batch, sample_name))
                )
                current_batch = []

            if len(pending_futures) >= max_pending:
                processed_reads += drain_one_pending_batch()

        if current_batch:
            pending_futures.append(executor.submit(_process_paf_record_batch, (current_batch, sample_name)))

        while pending_futures:
            processed_reads += drain_one_pending_batch()

    return processed_reads


def extract_transcript_info(transcripts: Dict, is_single_exon: bool) -> Dict:
    """Extract standardized transcript information from transcript objects"""
    return {
        tid: {
            'length': getattr(tinfo, 'length', 0),
            'is_single_exon': is_single_exon,
        }
        for tid, tinfo in transcripts.items()
    }


def initialize_transcript_stats(multi_exon_transcripts: Dict,
                                single_exon_transcripts: Dict) -> Dict[str, StreamingTranscriptStats]:
    """Initialize empty StreamingTranscriptStats for all collapsed transcripts."""
    all_transcript_info = {
        **extract_transcript_info(multi_exon_transcripts, is_single_exon=False),
        **extract_transcript_info(single_exon_transcripts, is_single_exon=True)
    }

    return _initialize_transcript_stats_from_info(all_transcript_info)


def merge_transcript_stats(target_stats: Dict[str, StreamingTranscriptStats],
                           source_stats: Dict[str, StreamingTranscriptStats]) -> None:
    """Merge per-sample transcript stats into a shared aggregate."""
    for tid, source_stat in source_stats.items():
        target_stat = target_stats[tid]
        target_stat.reads.extend(source_stat.reads)
        target_stat.samples_with_support.update(source_stat.samples_with_support)

        if target_stat.is_single_exon:
            target_stat.coverage += source_stat.coverage


def cache_streamed_metrics(alignment_result: StreamingAlignmentResult, output_dir: str) -> Tuple[Dict, Dict]:
    """
    Save streamed read metrics to the intermediate directory (read back by ``--resume``).

    Args:
        alignment_result: StreamingAlignmentResult from the alignment step
        output_dir: Directory where streamed metrics are cached

    Returns:
        Tuple of (per-transcript read metrics, splice-junction boundary reference)
    """
    if not isinstance(alignment_result, StreamingAlignmentResult):
        raise TypeError("cache_streamed_metrics expects a StreamingAlignmentResult")
    reads_info = alignment_result.reads_info
    boundary_junc_ref = alignment_result.boundary_junc_ref
    try:
        logger.info("Saving streamed alignment metrics to cache...")
        save_pickle(reads_info, os.path.join(output_dir, "reads_info.pkl"))
        save_pickle(boundary_junc_ref, os.path.join(output_dir, "boundary_junction.pkl"))
        logger.info("Saved streamed feature metrics to cache with MD5 checksums")
    except Exception as e:
        logger.warning(f"Failed to save streamed cache: {e}")
    return reads_info, boundary_junc_ref
