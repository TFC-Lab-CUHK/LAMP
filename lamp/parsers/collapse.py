"""
Processes output from input parser to merge obvious duplicates while preserving sample information
"""

import copy
import logging
from collections import defaultdict
from typing import Dict, List, Tuple

from interlap import InterLap

# Import from common package
from lamp.common.types import MergedTranscriptInfo, TranscriptInfo

logger = logging.getLogger(__name__)


class TranscriptMerger:
    """Handles clear-case transcript merging using Interlap for efficient overlap detection"""
    
    def __init__(self, single_exon_overlap_threshold: float = 0.5):
        self.single_exon_overlap_threshold = single_exon_overlap_threshold
        self.merge_stats = defaultdict(int)
        self.collapsed_counter = 0  # Sequential counter for naming
        
        # Create InterLap objects for each chromosome-strand combination
        self.interlap_objects = {}  # key: (chrom, strand), value: InterLap object
    
    def process_transcript_collection(self, transcript_collection: Dict[str, Dict[str, TranscriptInfo]]) -> Tuple[Dict[str, MergedTranscriptInfo], Dict[str, MergedTranscriptInfo]]:
        """
        Process transcript collection and return separated single-exon and multi-exon transcripts
        
        Args:
            transcript_collection: Output from input parser {sample_id: {transcript_id: TranscriptInfo}}
            
        Returns:
            Tuple of (single_exon_merged, multi_exon_merged)
        """
        logger.info("Collapsing transcripts")
        # Separate transcripts by exon count during initial processing
        # {chrom_strand: {(sample_id, transcript_id): MergedTranscriptInfo}}; transcript IDs repeat across samples
        single_exon_by_chrom_strand = defaultdict(dict)
        multi_exon_transcripts = []
        
        # Split transcripts by exon count
        for sample_id, transcripts in transcript_collection.items():
            for transcript_id, transcript in transcripts.items():
                # Create merged transcript and validate
                merged_transcript = self._create_merged_transcript(transcript, sample_id)
                if not merged_transcript._validate_structure():
                    continue
                
                # Separate by exon count immediately
                if merged_transcript.is_single_exon:
                    chrom_strand_key = (merged_transcript.chromosome, merged_transcript.strand)
                    single_exon_by_chrom_strand[chrom_strand_key][(sample_id, transcript_id)] = merged_transcript
                else:
                    multi_exon_transcripts.append(merged_transcript)
        
        total_single_exon = sum(len(transcripts) for transcripts in single_exon_by_chrom_strand.values())
        logger.info(f"Found {total_single_exon} single-exon and {len(multi_exon_transcripts)} multi-exon transcripts")
        
        # Create InterLap objects for single-exon transcripts (once per chromosome-strand)
        self._build_interlap_objects(single_exon_by_chrom_strand)
        
        # Process multi-exon transcripts (perfect junction matches)
        merged_multi_exon = self._merge_multi_exon_transcripts(multi_exon_transcripts)
        
        # Process single-exon transcripts (overlap-based using pre-created Interlap objects)
        merged_single_exon = self._merge_single_exon_transcripts_with_interlap(single_exon_by_chrom_strand)
        
        # Log statistics
        self._log_merge_statistics()
        
        return merged_single_exon, merged_multi_exon
    
    def _create_merged_transcript(self, transcript: TranscriptInfo, sample_id: str) -> MergedTranscriptInfo:
        """Create MergedTranscriptInfo from TranscriptInfo"""
        return MergedTranscriptInfo(
            transcript_id=transcript.transcript_id,
            chromosome=transcript.chromosome,
            strand=transcript.strand,
            start=transcript.start,
            end=transcript.end,
            exons=copy.deepcopy(transcript.exons),
            source_samples={sample_id},
            source_transcript_ids={transcript.transcript_id},
        )
    
    def _get_next_collapsed_id(self) -> str:
        """Generate sequential collapsed transcript ID"""
        self.collapsed_counter += 1
        return f"collapsed.{self.collapsed_counter}"
    
    def _build_interlap_objects(self, single_exon_by_chrom_strand: Dict[Tuple[str, str], Dict[Tuple[str, str], MergedTranscriptInfo]]):
        """Create InterLap objects for each chromosome-strand combination"""
        
        for chrom_strand_key, transcript_dict in single_exon_by_chrom_strand.items():
            inter = InterLap()
            
            # Batch add all transcripts
            for key, transcript in transcript_dict.items():
                inter.add((transcript.start, transcript.end, key))
            
            self.interlap_objects[chrom_strand_key] = inter
    
    def _merge_multi_exon_transcripts(self, transcripts: List[MergedTranscriptInfo]) -> Dict[str, MergedTranscriptInfo]:
        """Merge multi-exon transcripts with identical junction patterns"""
        logger.info("Processing multi-exon transcripts for perfect junction matches")
        
        # Group by junction signature
        junction_groups = defaultdict(list)
        for transcript in transcripts:
            signature = transcript.get_junction_signature()
            junction_groups[signature].append(transcript)
        
        merged_transcripts = {}
        
        for signature, group in junction_groups.items():
            if len(group) == 1:
                # Single transcript, no merging needed - assign new sequential ID
                transcript = group[0]
                new_id = self._get_next_collapsed_id()
                transcript.transcript_id = new_id
                merged_transcripts[new_id] = transcript
                self.merge_stats['multi_exon_no_merge'] += 1
            else:
                # Multiple transcripts with identical junctions - merge them
                merged_transcript = self._create_consensus_transcript(group)
                merged_transcripts[merged_transcript.transcript_id] = merged_transcript
                self.merge_stats['multi_exon_perfect_match'] += len(group)
                self.merge_stats['multi_exon_clusters'] += 1
                logger.debug(f"Merged {len(group)} transcripts with signature: {signature}")
        
        return merged_transcripts
    
    def _merge_single_exon_transcripts_with_interlap(self, single_exon_by_chrom_strand: Dict[Tuple[str, str], Dict[Tuple[str, str], MergedTranscriptInfo]]) -> Dict[str, MergedTranscriptInfo]:
        """Merge single-exon transcripts using pre-created Interlap objects"""
        logger.info("Processing single-exon transcripts for overlap-based merging")
        
        merged_transcripts = {}
        
        for chrom_strand_key, transcript_dict in single_exon_by_chrom_strand.items():
            if not transcript_dict:
                continue
                
            inter = self.interlap_objects[chrom_strand_key]
            # Find overlapping clusters efficiently
            overlap_clusters = self._find_overlap_transcript(transcript_dict, inter)
            
            # Process clusters
            for cluster in overlap_clusters:
                if len(cluster) == 1:
                    transcript = cluster[0]
                    transcript.transcript_id = self._get_next_collapsed_id()
                    merged_transcripts[transcript.transcript_id] = transcript
                    self.merge_stats['single_exon_no_merge'] += 1
                else:
                    merged_transcript = self._create_consensus_transcript(cluster)
                    merged_transcripts[merged_transcript.transcript_id] = merged_transcript
                    self.merge_stats['single_exon_overlap_merge'] += len(cluster)
                    self.merge_stats['single_exon_clusters'] += 1

        return merged_transcripts
    
    def _find_overlap_transcript(self, transcript_dict: Dict[Tuple[str, str], MergedTranscriptInfo], inter: InterLap) -> List[List[MergedTranscriptInfo]]:
        """Find clusters of overlapping single-exon transcripts using dynamic removal and pre-created InterLap"""
        if not transcript_dict:
            return []
        
        remaining = set(transcript_dict.keys())
        clusters = []
        
        while remaining:
            # Start new cluster
            start_id = remaining.pop()
            cluster = [transcript_dict[start_id]]
            to_check = [start_id]
            
            # BFS to find all connected transcripts
            while to_check:
                current_id = to_check.pop()
                current = transcript_dict[current_id]
                
                # Add overlapping transcripts that are not in a cluster yet (each joins once)
                for _, _, overlap_id in inter.find((current.start, current.end)):
                    if overlap_id not in remaining:
                        continue
                    overlap_transcript = transcript_dict[overlap_id]
                    if overlap_transcript.calculate_overlap_ratio(current) >= self.single_exon_overlap_threshold:
                        cluster.append(overlap_transcript)
                        remaining.remove(overlap_id)
                        to_check.append(overlap_id)
            
            clusters.append(cluster)
        
        return clusters
    
    def _create_consensus_transcript(self, transcripts: List[MergedTranscriptInfo]) -> MergedTranscriptInfo:
        """Create consensus transcript from a group of similar transcripts"""
        ref = transcripts[0]
        
        # Combine sample information efficiently
        all_samples = {s for t in transcripts for s in t.source_samples}
        all_source_ids = {id for t in transcripts for id in t.source_transcript_ids}  # Use set to deduplicate
        
        # Create consensus exons
        consensus_exons = copy.deepcopy(ref.exons)
        
        # For single-exon transcripts, update boundaries
        if ref.is_single_exon and len(consensus_exons) == 1:
            consensus_exons[0].start = min(t.start for t in transcripts)
            consensus_exons[0].end = max(t.end for t in transcripts)
        else:
            # For multi-exon, adjust first and last exon boundaries
            consensus_exons[0].start = min(t.start for t in transcripts)
            consensus_exons[-1].end = max(t.end for t in transcripts)

        return MergedTranscriptInfo(
            transcript_id=self._get_next_collapsed_id(),
            chromosome=ref.chromosome,
            strand=ref.strand,
            start=min(t.start for t in transcripts),
            end=max(t.end for t in transcripts),
            exons=consensus_exons,
            source_samples=all_samples,
            source_transcript_ids=all_source_ids,
        )
    
    def _log_merge_statistics(self):
        """Log merging statistics"""
        logger.info("-" * 60)
        logger.info("MERGE STATISTICS")
        logger.info("-" * 60)
        
        keys = ['multi_exon_no_merge', 'multi_exon_perfect_match', 'single_exon_no_merge', 'single_exon_overlap_merge']
        total_input = sum(self.merge_stats[k] for k in keys)
        total_output = (self.merge_stats['multi_exon_no_merge'] + self.merge_stats['multi_exon_clusters'] +
                       self.merge_stats['single_exon_no_merge'] + self.merge_stats['single_exon_clusters'])
        
        logger.info(f"Multi-exon: no_merge={self.merge_stats['multi_exon_no_merge']}, merged={self.merge_stats['multi_exon_perfect_match']} → {self.merge_stats['multi_exon_clusters']}")
        logger.info(f"Single-exon: no_merge={self.merge_stats['single_exon_no_merge']}, merged={self.merge_stats['single_exon_overlap_merge']} → {self.merge_stats['single_exon_clusters']}")
        logger.info(f"Overall: {total_input} → {total_output} transcripts ({total_input - total_output} merged)")
