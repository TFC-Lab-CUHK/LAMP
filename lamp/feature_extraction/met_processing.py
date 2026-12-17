"""Read-support features for multi-exon transcripts."""

import concurrent.futures
import logging
import multiprocessing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Set

import numpy as np

# Import from common package
from lamp.common.utils import (
    check_pickle_md5,
    compute_distribution_stats,
    load_pickle,
    save_pickle,
)

logger = logging.getLogger(__name__)

# Constants
LOGGING_INTERVAL = 1000  # Log progress every N transcripts

# ============== Data Classes ==============

@dataclass
class MultiExonTranscriptFeatures:
    """Aggregated features for a multi-exon transcript"""
    transcript_id: str
    
    # 1. Support features
    total_reads: int = 0
    unique_reads: int = 0
    unique_map_ratio: float = 0.0
    
    # 2.1 MAPQ distribution
    mapq_mean: float = 0.0
    mapq_sd: float = 0.0
    mapq_q10: float = 0.0
    mapq_q50: float = 0.0
    mapq_q90: float = 0.0
    
    # 2.2 Mismatch rate distribution
    mmrate_mean: float = 0.0
    mmrate_sd: float = 0.0
    mmrate_q10: float = 0.0
    mmrate_q50: float = 0.0
    mmrate_q90: float = 0.0
    
    # 2.3 Fraction of low-MAPQ reads
    frac_mapq_lt_20: float = 0.0
    
    # 2.4 & 2.5 Mismatch rate fractions
    frac_mmrate_gt_24: float = 0.0
    frac_mmrate_lt_17: float = 0.0
    
    # 3.1 Total clipping fraction distribution
    clipfrac_mean: float = 0.0
    clipfrac_sd: float = 0.0
    clipfrac_q10: float = 0.0
    clipfrac_q50: float = 0.0
    clipfrac_q90: float = 0.0
    frac_reads_clip_gt_10: float = 0.0
    
    # 3.1a 3' clipping fraction distribution
    clip3p_frac_mean: float = 0.0
    clip3p_frac_sd: float = 0.0
    clip3p_frac_q10: float = 0.0
    clip3p_frac_q50: float = 0.0
    clip3p_frac_q90: float = 0.0
    frac_reads_clip_3p_gt_10: float = 0.0
    
    # 3.1b 5' clipping fraction distribution
    clip5p_frac_mean: float = 0.0
    clip5p_frac_sd: float = 0.0
    clip5p_frac_q10: float = 0.0
    clip5p_frac_q50: float = 0.0
    clip5p_frac_q90: float = 0.0
    frac_reads_clip_5p_gt_10: float = 0.0
    
    # 3.2 Aligned fraction distribution
    alignedfrac_mean: float = 0.0
    alignedfrac_sd: float = 0.0
    alignedfrac_q10: float = 0.0
    alignedfrac_q50: float = 0.0
    alignedfrac_q90: float = 0.0
    frac_alignedfrac_lt_0_8: float = 0.0
    
    # 3.3 Large internal indels
    frac_reads_large_internal_indel: float = 0.0
    large_internal_indel_frac_mean: float = 0.0
    large_internal_indel_frac_sd: float = 0.0
    large_internal_indel_frac_q10: float = 0.0
    large_internal_indel_frac_q50: float = 0.0
    large_internal_indel_frac_q90: float = 0.0
    
    # 4. Sample count
    num_samples_with_reads: int = 0
    samples_with_support: Set[str] = field(default_factory=set)
    
    # 5. Transcript length
    length: int = 0

# ============== Feature Calculation ==============

def calculate_features_for_transcript(args):
    """
    Calculate all features for a single multi-exon transcript
    This function is designed for parallel processing
    """
    tid, transcript_stats = args

    # Initialize features
    features = MultiExonTranscriptFeatures(transcript_id=tid)
    
    # Set basic info
    features.length = transcript_stats.length
    reads = transcript_stats.reads
    
    # 1. Support features
    features.total_reads = len(reads)
    is_unique_values = np.fromiter((r.is_unique for r in reads), dtype=bool, count=features.total_reads)
    features.unique_reads = int(is_unique_values.sum())
    features.unique_map_ratio = features.unique_reads / features.total_reads if features.total_reads > 0 else 0.0
    
    # Extract value arrays once for statistics and threshold fractions.
    mapq_values = np.fromiter((r.mapq for r in reads), dtype=float, count=features.total_reads)
    mmrate_values = np.fromiter((r.mismatch_rate for r in reads), dtype=float, count=features.total_reads)
    clipfrac_values = np.fromiter((r.clip_frac for r in reads), dtype=float, count=features.total_reads)
    clip3p_frac_values = np.fromiter((r.clip_3p_frac for r in reads), dtype=float, count=features.total_reads)
    clip5p_frac_values = np.fromiter((r.clip_5p_frac for r in reads), dtype=float, count=features.total_reads)
    alignedfrac_values = np.fromiter((r.aligned_frac for r in reads), dtype=float, count=features.total_reads)
    indel_frac_values = np.fromiter((r.large_internal_indel_frac for r in reads), dtype=float, count=features.total_reads)
    has_large_indel_values = np.fromiter((r.has_large_internal_indel for r in reads), dtype=bool, count=features.total_reads)
    
    # 2.1 MAPQ distribution
    mapq_stats = compute_distribution_stats(mapq_values)
    features.mapq_mean = mapq_stats['mean']
    features.mapq_sd = mapq_stats['sd']
    features.mapq_q10 = mapq_stats['q10']
    features.mapq_q50 = mapq_stats['q50']
    features.mapq_q90 = mapq_stats['q90']
    
    # 2.2 Mismatch rate distribution
    mmrate_stats = compute_distribution_stats(mmrate_values)
    features.mmrate_mean = mmrate_stats['mean']
    features.mmrate_sd = mmrate_stats['sd']
    features.mmrate_q10 = mmrate_stats['q10']
    features.mmrate_q50 = mmrate_stats['q50']
    features.mmrate_q90 = mmrate_stats['q90']
    
    # 2.3-2.5 Fractions
    if features.total_reads > 0:
        features.frac_mapq_lt_20 = float(np.mean(mapq_values < 20))
        features.frac_mmrate_gt_24 = float(np.mean(mmrate_values > 0.24))
        features.frac_mmrate_lt_17 = float(np.mean(mmrate_values < 0.17))
    
    # 3.1 Total clipping fraction distribution
    clipfrac_stats = compute_distribution_stats(clipfrac_values)
    features.clipfrac_mean = clipfrac_stats['mean']
    features.clipfrac_sd = clipfrac_stats['sd']
    features.clipfrac_q10 = clipfrac_stats['q10']
    features.clipfrac_q50 = clipfrac_stats['q50']
    features.clipfrac_q90 = clipfrac_stats['q90']
    if features.total_reads > 0:
        features.frac_reads_clip_gt_10 = float(np.mean(clipfrac_values > 0.10))
    
    # 3.1a 3' clipping fraction distribution
    clip3p_stats = compute_distribution_stats(clip3p_frac_values)
    features.clip3p_frac_mean = clip3p_stats['mean']
    features.clip3p_frac_sd = clip3p_stats['sd']
    features.clip3p_frac_q10 = clip3p_stats['q10']
    features.clip3p_frac_q50 = clip3p_stats['q50']
    features.clip3p_frac_q90 = clip3p_stats['q90']
    if features.total_reads > 0:
        features.frac_reads_clip_3p_gt_10 = float(np.mean(clip3p_frac_values > 0.10))
    
    # 3.1b 5' clipping fraction distribution
    clip5p_stats = compute_distribution_stats(clip5p_frac_values)
    features.clip5p_frac_mean = clip5p_stats['mean']
    features.clip5p_frac_sd = clip5p_stats['sd']
    features.clip5p_frac_q10 = clip5p_stats['q10']
    features.clip5p_frac_q50 = clip5p_stats['q50']
    features.clip5p_frac_q90 = clip5p_stats['q90']
    if features.total_reads > 0:
        features.frac_reads_clip_5p_gt_10 = float(np.mean(clip5p_frac_values > 0.10))
    
    # 3.2 Aligned fraction distribution
    alignedfrac_stats = compute_distribution_stats(alignedfrac_values)
    features.alignedfrac_mean = alignedfrac_stats['mean']
    features.alignedfrac_sd = alignedfrac_stats['sd']
    features.alignedfrac_q10 = alignedfrac_stats['q10']
    features.alignedfrac_q50 = alignedfrac_stats['q50']
    features.alignedfrac_q90 = alignedfrac_stats['q90']
    if features.total_reads > 0:
        features.frac_alignedfrac_lt_0_8 = float(np.mean(alignedfrac_values < 0.8))
    
    # 3.3 Large internal indels
    if features.total_reads > 0:
        features.frac_reads_large_internal_indel = float(np.mean(has_large_indel_values))
    
    indel_frac_stats = compute_distribution_stats(indel_frac_values)
    features.large_internal_indel_frac_mean = indel_frac_stats['mean']
    features.large_internal_indel_frac_sd = indel_frac_stats['sd']
    features.large_internal_indel_frac_q10 = indel_frac_stats['q10']
    features.large_internal_indel_frac_q50 = indel_frac_stats['q50']
    features.large_internal_indel_frac_q90 = indel_frac_stats['q90']

    # 4. Sample count
    features.samples_with_support = transcript_stats.samples_with_support
    features.num_samples_with_reads = len(transcript_stats.samples_with_support)
    
    return features

# ============== Main Feature Processor ==============

class MetFeatureProcessor:
    """Calculate features for multi-exon transcripts from read information"""
    
    def __init__(self, threads: int = None):
        self.threads = threads or multiprocessing.cpu_count()
    
    def calculate_features(self, reads_info: Dict) -> Dict[str, MultiExonTranscriptFeatures]:
        """
        Calculate features for all multi-exon transcripts
        
        Args:
            reads_info: Dictionary of StreamingTranscriptStats
        
        Returns:
            Dictionary of transcript_id -> MultiExonTranscriptFeatures
        """
        # Filter for multi-exon transcripts only
        multi_exon_stats = {tid: stats for tid, stats in reads_info.items() if not stats.is_single_exon}
        
        if not multi_exon_stats:
            logger.warning("No multi-exon transcripts found in reads_info")
            return {}
        
        logger.info(f"Calculating features for {len(multi_exon_stats)} multi-exon transcripts")
        
        # Prepare arguments for parallel processing
        process_args = [
            (tid, stats)
            for tid, stats in multi_exon_stats.items()
        ]
        
        # Calculate features in parallel
        features = {}
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=self.threads) as executor:
            # Submit all tasks
            future_to_tid = {
                executor.submit(calculate_features_for_transcript, args): args[0]
                for args in process_args
            }
            
            # Collect results with progress logging
            n_transcript = 0
            total = len(future_to_tid)
            
            for future in concurrent.futures.as_completed(future_to_tid):
                tid = future_to_tid[future]
                try:
                    transcript_features = future.result()
                    features[tid] = transcript_features
                    n_transcript += 1
                    
                    if n_transcript % LOGGING_INTERVAL == 0 or n_transcript == total:
                        logger.info(f"Processed {n_transcript}/{total} transcripts")
                        
                except Exception as e:
                    logger.error(f"Error processing transcript {tid}: {e}")
                    # Create empty features for failed transcript
                    features[tid] = MultiExonTranscriptFeatures(transcript_id=tid)
        
        # Filter out transcripts with no full-length reads
        transcripts_with_support = {
            tid: feat for tid, feat in features.items() 
            if feat.total_reads > 0
        }
        
        logger.info("Completed feature calculation:")
        logger.info(f"  - Total multi-exon transcripts: {len(multi_exon_stats)}")
        logger.info(f"  - Transcripts with full-length reads: {len(transcripts_with_support)}")
        logger.info(f"  - Transcripts without support: {len(features) - len(transcripts_with_support)}")
        
        return transcripts_with_support


def met_feature_extraction(
    reads_info: Dict,
    threads: int = None,
    output_dir: str = ".",
) -> Dict[str, MultiExonTranscriptFeatures]:
    """
    Calculate features for multi-exon transcripts with resumable caching.
    
    Checks for existing feature pickle with MD5 verification. If valid pickle exists,
    loads it directly. Otherwise, performs feature calculation and saves the result.
    
    Args:
        reads_info: Dictionary of StreamingTranscriptStats
        threads: Number of worker processes
        output_dir: Directory to save/load feature pickle
    
    Returns:
        Dictionary of transcript_id -> MultiExonTranscriptFeatures
    """
    features_pkl = Path(output_dir) / "met_feature.pkl"
    
    # Check if valid pickle exists
    if check_pickle_md5(features_pkl):
        logger.info(f"Loading existing features from {features_pkl}")
        features = load_pickle(features_pkl)

        return features
    
    # Otherwise, calculate features
    logger.info("No valid cached features found, calculating from reads_info...")
    processor = MetFeatureProcessor(threads=threads)
    features = processor.calculate_features(reads_info)
    
    # Save with MD5
    logger.info(f"Saving features to {features_pkl}")
    save_pickle(features, features_pkl)
    
    return features
