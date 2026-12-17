"""Read-support features for single-exon transcripts."""

import concurrent.futures
import logging
import multiprocessing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
from sklearn.linear_model import LinearRegression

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
TERMINUS_TOLERANCE = 50  # Tolerance for canonical terminus detection (bp)
TRUNCATION_THRESHOLD = 0.8  # Threshold for full-length reads
TRUNCATION_LOWER_THRESHOLD = 0.5  # Threshold for truncated reads

# ============== Data Classes ==============

@dataclass
class SingleExonTranscriptFeatures:
    """Features for single-exon transcript validation"""
    transcript_id: str
    
    # 1. Basic features
    total_reads: int = 0
    unique_reads: int = 0
    unique_map_ratio: float = 0.0

    # Coverage distribution features (5)
    coverage_cv: float = 0.0
    coverage_3p_5p_ratio: float = 0.0
    coverage_slope: float = 0.0
    zero_coverage_fraction: float = 0.0
    coverage_gini: float = 0.0
    
    # Terminus features (4)
    frac_canonical_5p: float = 0.0
    frac_canonical_3p: float = 0.0
    mean_5p_offset: float = 0.0
    start_position_entropy: float = 0.0
    
    # Read length features
    alignedfrac_mean: float = 0.0
    alignedfrac_sd: float = 0.0
    alignedfrac_q10: float = 0.0
    alignedfrac_q50: float = 0.0
    alignedfrac_q90: float = 0.0
    frac_full_length: float = 0.0
    frac_truncated_read: float = 0.0
    read_length_cv: float = 0.0
    
    # Clipping features
    clipfrac_mean: float = 0.0
    clipfrac_sd: float = 0.0
    clipfrac_q10: float = 0.0
    clipfrac_q50: float = 0.0
    clipfrac_q90: float = 0.0
    frac_reads_clip_gt_10: float = 0.0

    # 3' clipping fraction distribution
    clip3p_frac_mean: float = 0.0
    clip3p_frac_sd: float = 0.0
    clip3p_frac_q10: float = 0.0
    clip3p_frac_q50: float = 0.0
    clip3p_frac_q90: float = 0.0
    frac_reads_clip_3p_gt_10: float = 0.0
    
    # 5' clipping fraction distribution
    clip5p_frac_mean: float = 0.0
    clip5p_frac_sd: float = 0.0
    clip5p_frac_q10: float = 0.0
    clip5p_frac_q50: float = 0.0
    clip5p_frac_q90: float = 0.0
    frac_reads_clip_5p_gt_10: float = 0.0
    
    # Mapping quality features (5)
    mapq_mean: float = 0.0
    mapq_sd: float = 0.0
    mapq_q10: float = 0.0
    mapq_q50: float = 0.0
    mapq_q90: float = 0.0
    
    # Mismatch rate features (5)
    mmrate_mean: float = 0.0
    mmrate_sd: float = 0.0
    mmrate_q10: float = 0.0
    mmrate_q50: float = 0.0
    mmrate_q90: float = 0.0
    
    # Additional metadata
    length: int = 0
    num_samples_with_reads: int = 0
    samples_with_support: Set[str] = field(default_factory=set)

# ============== Coverage and Statistical Utility Functions ==============

def calculate_gini_coefficient(values: np.ndarray) -> float:
    """
    Calculate Gini coefficient for coverage inequality
    0 = perfect equality, 1 = perfect inequality
    """
    if len(values) == 0 or np.sum(values) == 0:
        return 0.0
    
    # Sort values
    sorted_values = np.sort(values)
    n = len(sorted_values)
    
    # Calculate cumulative sum
    cumsum = np.cumsum(sorted_values)
    
    # Gini coefficient formula
    return (2 * np.sum((np.arange(1, n + 1)) * sorted_values)) / (n * cumsum[-1]) - (n + 1) / n

def calculate_shannon_entropy(positions: List[int], length: int, window_size: int = 50) -> float:
    """
    Calculate Shannon entropy for position distribution
    Higher entropy = more dispersed starts (bad for single-exon)
    Lower entropy = concentrated starts (good for single-exon)
    """
    if not positions:
        return 0.0
    
    # Create bins of window_size bp
    n_bins = max(1, length // window_size)
    bin_counts = np.zeros(n_bins)
    
    for pos in positions:
        bin_idx = min(pos // window_size, n_bins - 1)
        bin_counts[bin_idx] += 1
    
    # Calculate probabilities
    total = np.sum(bin_counts)
    if total == 0:
        return 0.0
    
    probabilities = bin_counts / total
    
    # Calculate entropy
    entropy = 0.0
    for p in probabilities:
        if p > 0:
            entropy -= p * np.log2(p)
    
    # Normalize by maximum possible entropy
    max_entropy = np.log2(n_bins)
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    
    return normalized_entropy

def calculate_coverage_slope(coverage: np.ndarray) -> float:
    """
    Calculate linear regression slope of coverage from 5' to 3'
    Negative slope indicates 3' bias (potential degradation)
    """
    if len(coverage) == 0 or np.sum(coverage) == 0:
        return 0.0
    
    # Create position array
    positions = np.arange(len(coverage)).reshape(-1, 1)
    
    # Fit linear regression
    try:
        model = LinearRegression()
        model.fit(positions, coverage)
        slope = float(model.coef_[0])
        
        # Normalize by mean coverage to make it comparable across transcripts
        mean_cov = np.mean(coverage)
        if mean_cov > 0:
            slope = slope / mean_cov
        
        return slope
    except Exception:
        return 0.0

# ============== Feature Calculation ==============

def calculate_features_for_transcript(args):
    """
    Calculate all features for a single single-exon transcript
    This function is designed for parallel processing
    """
    transcript_id, transcript_stats = args
    
    # Initialize features
    features = SingleExonTranscriptFeatures(transcript_id=transcript_id)
    
    # Set basic info
    features.length = transcript_stats.length
    reads = transcript_stats.reads
    features.total_reads = len(reads)
    
    # Unique mapping fraction (MAPQ > 0)
    is_unique_values = np.fromiter((r.is_unique for r in reads), dtype=bool, count=features.total_reads)
    features.unique_reads = int(is_unique_values.sum())
    features.unique_map_ratio = features.unique_reads / features.total_reads if features.total_reads > 0 else 0.0

    # If no reads, return empty features
    if not reads:
        logger.debug(f"No reads for {transcript_id}")
        return features

    alignedfrac_values = np.fromiter((r.aligned_frac for r in reads), dtype=float, count=features.total_reads)
    read_lengths = np.fromiter((r.read_length for r in reads), dtype=float, count=features.total_reads)
    clipfrac_values = np.fromiter((r.clip_frac for r in reads), dtype=float, count=features.total_reads)
    clip3p_frac_values = np.fromiter((r.clip_3p_frac for r in reads), dtype=float, count=features.total_reads)
    clip5p_frac_values = np.fromiter((r.clip_5p_frac for r in reads), dtype=float, count=features.total_reads)
    mapq_values = np.fromiter((r.mapq for r in reads), dtype=float, count=features.total_reads)
    mmrate_values = np.fromiter((r.mismatch_rate for r in reads), dtype=float, count=features.total_reads)
    
    # ============== Coverage Features ==============
    if transcript_stats.coverage is not None and len(transcript_stats.coverage) > 0:
        non_zero_indices = np.where(transcript_stats.coverage > 0)[0]
        if len(non_zero_indices) > 0:
            first_non_zero = non_zero_indices[0]
            last_non_zero = non_zero_indices[-1]
            effective_length = last_non_zero - first_non_zero + 1
            coverage = transcript_stats.coverage[first_non_zero:last_non_zero + 1]
        
            # Coverage CV
            if len(coverage) > 0:
                mean_cov = np.mean(coverage)
                std_cov = np.std(coverage)
                features.coverage_cv = std_cov / mean_cov if mean_cov > 0 else 0.0
        
                # Coverage 3' to 5' ratio
                quarter_len = max(1, len(coverage) // 4)
                coverage_5p = coverage[:quarter_len]
                coverage_3p = coverage[-quarter_len:]
                
                mean_5p = np.mean(coverage_5p) if len(coverage_5p) > 0 else 0.0
                mean_3p = np.mean(coverage_3p) if len(coverage_3p) > 0 else 0.0
                features.coverage_3p_5p_ratio = mean_3p / (mean_5p + 1e-10)  # Add small value to avoid division by zero
                
                # Coverage slope
                features.coverage_slope = calculate_coverage_slope(coverage)
                
                # Zero coverage fraction
                features.zero_coverage_fraction = np.sum(coverage == 0) / len(coverage)
                
                # Gini coefficient
                features.coverage_gini = calculate_gini_coefficient(coverage)
    
            # ============== Terminus Features ==============
            # Adjust read positions relative to coverage boundaries
            read_starts = [r.read_start - first_non_zero for r in reads 
                          if first_non_zero <= r.read_start <= last_non_zero]
            read_ends = [r.read_end - first_non_zero for r in reads
                        if first_non_zero <= r.read_end <= last_non_zero]
    
            # Canonical 5' fraction (within tolerance of transcript start)
            canonical_5p_reads = sum(1 for start in read_starts if start <= TERMINUS_TOLERANCE)
            features.frac_canonical_5p = canonical_5p_reads / features.total_reads if features.total_reads > 0 else 0.0

            # Canonical 3' fraction (within tolerance of transcript end)
            canonical_3p_reads = sum(1 for end in read_ends if end >= effective_length - TERMINUS_TOLERANCE)
            features.frac_canonical_3p = canonical_3p_reads / features.total_reads if features.total_reads > 0 else 0.0

            # Mean 5' offset
            features.mean_5p_offset = np.mean(read_starts) if read_starts else 0.0

            # Start position entropy
            features.start_position_entropy = calculate_shannon_entropy(read_starts, effective_length)
    
    # ============== Read Length Features ==============
    if alignedfrac_values.size > 0:
        alignedfrac_stats = compute_distribution_stats(alignedfrac_values)
        features.alignedfrac_mean = alignedfrac_stats['mean']
        features.alignedfrac_sd = alignedfrac_stats['sd']
        features.alignedfrac_q10 = alignedfrac_stats['q10']
        features.alignedfrac_q50 = alignedfrac_stats['q50']
        features.alignedfrac_q90 = alignedfrac_stats['q90']

        features.frac_full_length = float(np.mean(alignedfrac_values > TRUNCATION_THRESHOLD))
        features.frac_truncated_read = float(np.mean(alignedfrac_values < TRUNCATION_LOWER_THRESHOLD))

    # Read length CV
    if read_lengths.size > 0:
        mean_rl = np.mean(read_lengths)
        std_rl = np.std(read_lengths)
        features.read_length_cv = std_rl / mean_rl if mean_rl > 0 else 0.0
    
    # ============== Clipping Features ==============
    if clipfrac_values.size > 0:
        clipfrac_stats = compute_distribution_stats(clipfrac_values)
        features.clipfrac_mean = clipfrac_stats['mean']
        features.clipfrac_sd = clipfrac_stats['sd']
        features.clipfrac_q10 = clipfrac_stats['q10']
        features.clipfrac_q50 = clipfrac_stats['q50']
        features.clipfrac_q90 = clipfrac_stats['q90']

        features.frac_reads_clip_gt_10 = float(np.mean(clipfrac_values > 0.10))
    
    if clip3p_frac_values.size > 0:
        clip3p_stats = compute_distribution_stats(clip3p_frac_values)
        features.clip3p_frac_mean = clip3p_stats['mean']
        features.clip3p_frac_sd = clip3p_stats['sd']
        features.clip3p_frac_q10 = clip3p_stats['q10']
        features.clip3p_frac_q50 = clip3p_stats['q50']
        features.clip3p_frac_q90 = clip3p_stats['q90']

        features.frac_reads_clip_3p_gt_10 = float(np.mean(clip3p_frac_values > 0.10))
    
    if clip5p_frac_values.size > 0:
        clip5p_stats = compute_distribution_stats(clip5p_frac_values)
        features.clip5p_frac_mean = clip5p_stats['mean']
        features.clip5p_frac_sd = clip5p_stats['sd']
        features.clip5p_frac_q10 = clip5p_stats['q10']
        features.clip5p_frac_q50 = clip5p_stats['q50']
        features.clip5p_frac_q90 = clip5p_stats['q90']

        features.frac_reads_clip_5p_gt_10 = float(np.mean(clip5p_frac_values > 0.10))
    
    # ============== Mapping Quality Features ==============
    if mapq_values.size > 0:
        mapq_stats = compute_distribution_stats(mapq_values)
        features.mapq_mean = mapq_stats['mean']
        features.mapq_sd = mapq_stats['sd']
        features.mapq_q10 = mapq_stats['q10']
        features.mapq_q50 = mapq_stats['q50']
        features.mapq_q90 = mapq_stats['q90']
    
    # ============== Mismatch Rate Features ==============
    if mmrate_values.size > 0:
        mmrate_stats = compute_distribution_stats(mmrate_values)
        features.mmrate_mean = mmrate_stats['mean']
        features.mmrate_sd = mmrate_stats['sd']
        features.mmrate_q10 = mmrate_stats['q10']
        features.mmrate_q50 = mmrate_stats['q50']
        features.mmrate_q90 = mmrate_stats['q90']
    
    # ============== Sample Support ==============
    # Get unique samples
    features.samples_with_support = transcript_stats.samples_with_support
    features.num_samples_with_reads = len(transcript_stats.samples_with_support)
    
    return features

# ============== Main Feature Processor ==============

class SetFeatureProcessor:
    """Calculate features for single-exon transcripts from read information"""
    
    def __init__(self, threads: int = None):
        self.threads = threads or multiprocessing.cpu_count()
    
    def calculate_features(self, 
                          reads_info: Dict) -> Dict[str, SingleExonTranscriptFeatures]:
        """
        Calculate features for all single-exon transcripts
        
        Args:
            reads_info: Dictionary of StreamingTranscriptStats
        
        Returns:
            Dictionary of transcript_id -> SingleExonTranscriptFeatures
        """
        # Filter for single-exon transcripts only
        single_exon_stats = {
            tid: stats for tid, stats in reads_info.items() 
            if stats.is_single_exon
        }
        
        if not single_exon_stats:
            logger.warning("No single-exon transcripts found in reads_info")
            return {}
        
        logger.info(f"Calculating features for {len(single_exon_stats)} single-exon transcripts")
        
        # Prepare arguments for parallel processing
        process_args = [
            (tid, stats)
            for tid, stats in single_exon_stats.items()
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
            completed = 0
            total = len(future_to_tid)
            
            for future in concurrent.futures.as_completed(future_to_tid):
                tid = future_to_tid[future]
                try:
                    transcript_features = future.result()
                    features[tid] = transcript_features
                    completed += 1
                    
                    if completed % LOGGING_INTERVAL == 0 or completed == total:
                        logger.info(f"Processed {completed}/{total} transcripts")
                        
                except Exception as e:
                    logger.error(f"Error processing transcript {tid}: {e}")
                    # Create empty features for failed transcript
                    features[tid] = SingleExonTranscriptFeatures(transcript_id=tid)
        
        # Filter out transcripts with no reads
        transcripts_with_support = {
            tid: feat for tid, feat in features.items() 
            if feat.total_reads > 0
        }
        
        logger.info("Completed feature calculation:")
        logger.info(f"  - Total single-exon transcripts: {len(single_exon_stats)}")
        logger.info(f"  - Transcripts with reads: {len(transcripts_with_support)}")
        logger.info(f"  - Transcripts without support: {len(features) - len(transcripts_with_support)}")
        
        return transcripts_with_support


def set_feature_extraction(
    reads_info: Dict,
    threads: int = None,
    output_dir: str = ".",
) -> Dict[str, SingleExonTranscriptFeatures]:
    """
    Calculate features for single-exon transcripts with resumable caching.
    
    Checks for existing feature pickle with MD5 verification. If valid pickle exists,
    loads it directly. Otherwise, performs feature calculation and saves the result.
    
    Args:
        reads_info: Dictionary of StreamingTranscriptStats
        threads: Number of worker processes
        output_dir: Directory to save/load feature pickle
    
    Returns:
        Dictionary of transcript_id -> SingleExonTranscriptFeatures
    """
    features_pkl = Path(output_dir) / "set_feature.pkl"
    
    # Check if valid pickle exists
    if check_pickle_md5(features_pkl):
        logger.info(f"Loading existing features from {features_pkl}")
        features = load_pickle(features_pkl)

        return features
    
    # Otherwise, calculate features
    logger.info("No valid cached features found, calculating from reads_info...")
    processor = SetFeatureProcessor(threads=threads)
    features = processor.calculate_features(reads_info)
    
    # Save with MD5
    logger.info(f"Saving features to {features_pkl}")
    save_pickle(features, features_pkl)
    
    return features
