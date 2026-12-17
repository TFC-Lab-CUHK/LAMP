"""Transcript end-site refinement: detect alternative polyadenylation sites by GMM clustering of read end positions."""

import logging
import multiprocessing
import warnings
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

from lamp.common.types import ApaStats

logger = logging.getLogger(__name__)


class TerminationSiteAnalyzer:
    """Analyze read end sites using GMM with consensus validation for large datasets"""
    
    def __init__(self,
                 min_cluster_size,
                 max_k,
                 min_distance,
                 min_relative_dominance,
                 downsample_threshold,
                 min_sharpness,
                 n_iterations):
        """
        Initialize analyzer using GMM approach
        
        Args:
            min_cluster_size: Minimum reads in a termination cluster
            max_k: Maximum number of GMM components
            min_distance: Minimum distance between peaks
            min_relative_dominance: Minimum cluster size relative to the largest cluster
            downsample_threshold: Read count above which the consensus of downsampled runs is used
            min_sharpness: Minimum sharpness score for peaks
            n_iterations: Number of downsampling iterations when there are more than downsample_threshold reads
        """
        self.min_cluster_size = min_cluster_size
        self.max_k = max_k
        self.min_distance = min_distance
        self.min_relative_dominance = min_relative_dominance
        self.downsample_threshold = downsample_threshold
        self.min_sharpness = min_sharpness
        self.n_iterations = n_iterations

    def find_termination_peaks(self, read_end_sites: np.ndarray) -> List[Tuple[int, int]]:
        """
        Find termination peaks from read end sites
        
        For > downsample_threshold reads: Use multiple iterations, keep only peaks found in ALL
        For ≤ downsample_threshold reads: Use single pass
        
        Args:
            read_end_sites: 0-based read end positions from alignments
        
        Returns:
            List of (0-based position, read_count) tuples for significant peaks
        """
        if len(read_end_sites) < self.min_cluster_size:
            return []
        
        # If large dataset, use consensus approach
        if len(read_end_sites) > self.downsample_threshold:
            return self._find_peaks_with_iterations(read_end_sites)
        
        # Otherwise, use standard single-pass approach
        return self._find_peaks_single_pass(read_end_sites)
    
    def _find_peaks_with_iterations(self, read_end_sites: np.ndarray) -> List[Tuple[int, int]]:
        """
        Run multiple iterations and keep only peaks found in ALL iterations
        """
        # Store peaks and counts from each iteration
        all_peaks = {}
        peak2iteration = defaultdict(list)
        
        for i in range(self.n_iterations):
            # Different random seed for each iteration
            np.random.seed(42 + i)

            # Downsample to self.downsample_threshold
            downsampled = self._read_downsample(read_end_sites, target_size=self.downsample_threshold)

            # Find peaks on downsampled data
            peaks = self._find_peaks_single_pass(downsampled)
            
            # Store both positions and counts
            for p in peaks:
                all_peaks[(i, p[0])] = p[1]
                peak2iteration[p[0]].append(i)
        
        all_pos = [pos for (_, pos) in all_peaks.keys()]

        # Find intersection - peaks that appear in ALL iterations
        if not all_pos:
            return []

        # Extract consensus positions
        consensus_peaks = []
        processed_positions = set()
        
        # Find peaks that appear in all iterations (within tolerance)
        for position in set(all_pos):
            if position in processed_positions:
                continue
                
            # Count similar peaks across iterations
            similar_peaks = [pos for pos in all_pos if abs(pos - position) <= 5]

            if len(similar_peaks) >= self.n_iterations:
                mode_pos = Counter(similar_peaks).most_common(1)[0][0]
                pos_count = all_peaks[(peak2iteration[mode_pos][0], mode_pos)]
                consensus_peaks.append((mode_pos, pos_count))
                processed_positions.update(similar_peaks)
        
        return sorted(consensus_peaks, key=lambda x: x[0])
    
    def _find_peaks_single_pass(self, read_end_sites: np.ndarray) -> List[Tuple[int, int]]:
        """
        Core GMM peak detection logic
        """
        # Convert to DataFrame for GMM
        df = pd.DataFrame(read_end_sites, columns=['position'])
        
        # Find optimal k using silhouette score
        k_optimal = self._find_optimal_k(df)
        
        if k_optimal == 1:
            # Single cluster - find the mode
            position_counts = Counter(read_end_sites)
            most_common = position_counts.most_common(1)[0]
            return [(most_common[0], most_common[1])]
        
        # Fit GMM with optimal k
        gmm = GaussianMixture(n_components=k_optimal, random_state=0)
        gmm.fit(df)
        labels = gmm.predict(df)
        
        # Add labels to dataframe
        df['labels'] = labels
        
        # Find significant clusters
        return self._extract_termination_sites(df)

    def _read_downsample(self, read_end_sites: np.ndarray,
                        target_size: int = 2000,
                        min_bin_width: int = 5) -> np.ndarray:
        """
        Intelligently downsample read end sites while preserving distribution shape.
        """
        original_size = len(read_end_sites)
        
        # If already small enough, return as is
        if original_size <= target_size:
            return read_end_sites
        
        # Calculate optimal number of bins
        data_range = read_end_sites.max() - read_end_sites.min()
        n_bins = min(100, max(20, data_range // min_bin_width))
        
        # Create histogram
        hist, bin_edges = np.histogram(read_end_sites, bins=n_bins)
        
        # Calculate proportional samples per bin
        downsampled_positions = []
        
        for i in range(len(hist)):
            if hist[i] == 0:
                continue
            
            # Get positions in this bin
            bin_start = bin_edges[i]
            bin_end = bin_edges[i + 1]
            bin_mask = (read_end_sites >= bin_start) & (read_end_sites < bin_end)
            bin_positions = read_end_sites[bin_mask]
            
            # Calculate samples from this bin
            bin_proportion = hist[i] / original_size
            n_samples_from_bin = max(1, int(target_size * bin_proportion))
            
            # Special handling for high-density bins
            if hist[i] > original_size * 0.05:
                n_samples_from_bin = max(n_samples_from_bin, int(target_size * 0.1))
            
            n_samples_from_bin = min(n_samples_from_bin, len(bin_positions))
            
            # Sample from bin
            unique_positions, counts = np.unique(bin_positions, return_counts=True)
            
            if len(unique_positions) <= n_samples_from_bin:
                for pos, count in zip(unique_positions, counts):
                    n_duplicates = max(1, int(n_samples_from_bin * count / len(bin_positions)))
                    downsampled_positions.extend([pos] * n_duplicates)
            else:
                probabilities = counts / counts.sum()
                sampled_unique = np.random.choice(
                    unique_positions,
                    size=n_samples_from_bin,
                    replace=True,
                    p=probabilities
                )
                downsampled_positions.extend(sampled_unique)
        
        return np.array(downsampled_positions)

    def _find_optimal_k(self, df: pd.DataFrame) -> int:
        """Find optimal number of clusters using silhouette score"""
        max_sil = -1
        k_optimal = 1
        
        with warnings.catch_warnings(record=True):
            warnings.filterwarnings("ignore")
            
            for k in range(2, min(self.max_k + 1, len(df))):
                try:
                    gmm = GaussianMixture(n_components=k, random_state=0)
                    gmm.fit(df)
                    labels = gmm.predict(df)
                    
                    if len(np.unique(labels)) < 2:
                        continue
                    
                    curr_sil = silhouette_score(df, labels, metric='euclidean')
                    
                    if curr_sil > max_sil:
                        max_sil = curr_sil
                        k_optimal = k
                        
                except Exception:
                    break
        return k_optimal

    def _is_peak_sharp(self, position: int, read_end_sites: np.ndarray) -> bool:
        """Check if peak is sharp using IQR method"""
        # Get positions near this peak
        window_reads = read_end_sites[
            (read_end_sites >= position - self.min_distance/2) &
            (read_end_sites <= position + self.min_distance/2)
        ]
        
        if len(window_reads) < self.min_cluster_size:
            return False
        
        # Calculate IQR
        q75, q25 = np.percentile(window_reads, [75, 25])
        iqr = q75 - q25
        
        # Calculate sharpness
        sharpness = 1.0 - (iqr / self.min_distance)
        return bool(sharpness >= self.min_sharpness)
    
    def _extract_termination_sites(self, df: pd.DataFrame) -> List[Tuple[int, int]]:
        """Extract termination sites from clustered data"""
        termination_sites = []
        
        # Count reads per cluster
        cluster_counts = Counter(df['labels'])
        
        # Filter by minimum size
        valid_clusters = {k: v for k, v in cluster_counts.items() 
                         if v >= self.min_cluster_size}
        
        if not valid_clusters:
            return []
        
        # Sort by size
        valid_clusters = dict(sorted(valid_clusters.items(), 
                                   key=lambda x: x[1], reverse=True))
        dominant_cluster_size = list(valid_clusters.values())[0]
        used_positions = set()
        
        for cluster_id, cluster_size in valid_clusters.items():
            cluster_data = df[df['labels'] == cluster_id]['position']
            
            # Find mode
            position_counts = Counter(cluster_data.tolist())
            mode_position = position_counts.most_common(1)[0][0]
            
            # Check sharpness
            if not self._is_peak_sharp(mode_position, df['position'].to_numpy()):
                continue
            
            # Check relative dominance
            if cluster_size < self.min_relative_dominance * dominant_cluster_size:
                continue
            
            # Check distance from other peaks
            too_close = False
            for used_pos in used_positions:
                if abs(mode_position - used_pos) < self.min_distance:
                    too_close = True
                    break
            
            if not too_close:
                termination_sites.append((mode_position, cluster_size))
                used_positions.add(mode_position)
        
        return sorted(termination_sites, key=lambda x: x[0])


# ============================================================================
# Parallel Processing Function
# ============================================================================

def process_single_transcript(transcript_id: str,
                                         read_end_sites: np.ndarray,
                                         tes_analyzer_params: Dict) -> Tuple[str, ApaStats]:
    """
    Process a single transcript for TES analysis - designed for parallel execution
    
    Args:
        transcript_id: Transcript identifier
        read_end_sites: read end positions from alignments
        tes_analyzer_params: Parameters for TerminationSiteAnalyzer
    
    Returns:
        Tuple of (transcript_id, ApaStats)
    """
    # Create analyzer for this transcript
    tes_analyzer = TerminationSiteAnalyzer(**tes_analyzer_params)
    
    # Check if we have enough reads for TES analysis
    min_cluster_size = tes_analyzer_params['min_cluster_size']
    
    if len(read_end_sites) < min_cluster_size:
        # Use most supported end site
        mode_position = int(Counter(read_end_sites).most_common(1)[0][0])
        return transcript_id, ApaStats(
            has_apa=False,
            apa_sites=[(mode_position, len(read_end_sites))],
            dominant_termination=mode_position
        )
    else:
        # Find TES peaks using TerminationSiteAnalyzer
        valid_peaks = tes_analyzer.find_termination_peaks(read_end_sites)
        
        # If no valid peaks found, use dominant end
        if not valid_peaks:
            mode_position = int(Counter(read_end_sites).most_common(1)[0][0])
            return transcript_id, ApaStats(
                has_apa=False,
                apa_sites=[(mode_position, len(read_end_sites))],
                dominant_termination=mode_position
            )
        
        # Sort peaks by count (descending)
        valid_peaks = sorted(valid_peaks, key=lambda x: x[1], reverse=True)
        has_apa = len(valid_peaks) > 1
        
        return transcript_id, ApaStats(
            has_apa=has_apa,
            apa_sites=valid_peaks,
            dominant_termination=valid_peaks[0][0]
        )


# ============================================================================
# Parallel TES Analyzer
# ============================================================================

class ParallelTESAnalyzer:
    """
    Parallel version of transcript TES analyzer using joblib
    """
    
    def __init__(self,
                 min_cluster_size: int = 10,
                 max_k: int = 5,
                 min_distance: int = 50,
                 min_relative_dominance: float = 0.1,
                 downsample_threshold: int = 2000,
                 n_iterations: int = 5,
                 min_sharpness: float = 0.5,
                 n_jobs: int = -1):
        """
        Initialize parallel TES analyzer
        
        Args:
            min_cluster_size: Minimum reads in a termination cluster
            max_k: Maximum number of GMM components
            min_distance: Minimum distance between peaks
            min_relative_dominance: Minimum relative size for a cluster
            downsample_threshold: Threshold for applying consensus approach
            n_iterations: Number of iterations for consensus
            min_sharpness: Minimum sharpness score for peaks
            n_jobs: Number of parallel jobs (-1 for all CPUs, -2 for all but one)
        """
        self.min_cluster_size = min_cluster_size
        self.max_k = max_k
        self.min_distance = min_distance
        self.min_relative_dominance = min_relative_dominance
        self.downsample_threshold = downsample_threshold
        self.min_sharpness = min_sharpness
        self.n_iterations = n_iterations
        self.n_jobs = n_jobs
        
        # Package TES analyzer parameters for parallel execution
        self.tes_analyzer_params = {
            'min_cluster_size': self.min_cluster_size,
            'max_k': self.max_k,
            'min_distance': self.min_distance,
            'min_relative_dominance': self.min_relative_dominance,
            'downsample_threshold': self.downsample_threshold,
            'min_sharpness': self.min_sharpness,
            'n_iterations': self.n_iterations
        }
        
        # Log parallel configuration
        if n_jobs == -1:
            actual_jobs = multiprocessing.cpu_count()
        elif n_jobs == -2:
            actual_jobs = max(1, multiprocessing.cpu_count() - 1)
        else:
            actual_jobs = n_jobs
        logger.info(f"Initialized parallel TES analyzer with {actual_jobs} workers")

    def analyze_tes(self,
                    reads_info: Dict, 
                    pu_confidence: Dict) -> Dict[str, ApaStats]:
        """
        Analyze termination sites for transcripts in parallel
        
        Args:
            reads_info: Dictionary contains all supporting reads info with transcript IDs as keys 
            pu_confidence: Dictionary with transcript IDs as keys and assessed confidence as values
        
        Returns:
            Dictionary with transcript IDs as keys and ApaStats as values
        """

        # Keep transcripts that pass the confidence, expression and truncation filters
        valid_transcripts = []
        for transcript_id in pu_confidence:

            if transcript_id not in reads_info:
                logger.warning(f"Transcript {transcript_id} has no support data")
                continue

            pu_info = pu_confidence[transcript_id]
            if pu_info.pass_confidence_filter and pu_info.pass_expression_filter and pu_info.pass_truncation_filter:
                reads = reads_info[transcript_id].reads
                if not reads:
                    logger.warning(f"Transcript {transcript_id} has no read support")
                    continue

            # Sorted read end positions
                read_end_sites = np.sort(np.array([read.read_end for read in reads]))
                valid_transcripts.append((
                    transcript_id,
                    read_end_sites
                ))
        
        # Process transcripts in parallel using joblib
        # backend='loky' is default and works well with scikit-learn/GMM
        logger.info("Starting parallel TES analysis")

        parallel_results = Parallel(n_jobs=self.n_jobs,
                                   backend='loky')(
            delayed(process_single_transcript)(
                transcript_id,
                read_end_sites,
                self.tes_analyzer_params
            ) for transcript_id, read_end_sites in tqdm(valid_transcripts, desc="TES Analysis")
        )
        
        # Combine results
        results = {}
        n_apa = 0
        
        for transcript_id, termination_loci in parallel_results:
            results[transcript_id] = termination_loci
            if termination_loci.has_apa:
                n_apa += 1
        
        logger.info(f"TES analysis complete: {n_apa} transcripts with identified alternative TES")

        return results
