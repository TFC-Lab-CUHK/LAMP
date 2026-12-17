"""
Identify Positive Transcripts by Comparing Positive GTF with Collapsed Transcripts

This module matches transcripts from a positive GTF file with collapsed transcripts
based on structural similarity:
- Multi-exon transcripts: Match by identical splicing junctions
- Single-exon transcripts: Match by genomic overlap ratio
"""

import logging
from collections import defaultdict
from typing import Dict, Optional, Set, Tuple

from interlap import InterLap

from lamp.common.types import MergedTranscriptInfo
from lamp.parsers.input_parser import InputParser

logger = logging.getLogger(__name__)


class PositiveTranscriptIdentifier:
    """Identify positive transcripts by comparing positive GTF with collapsed transcripts"""
    
    def __init__(self, 
                 single_exon_overlap_threshold: float = 0.5):
        """
        Initialize identifier
        
        Args:
            single_exon_overlap_threshold: Minimum overlap ratio for single-exon matching
        """
        self.overlap_threshold = single_exon_overlap_threshold
        logger.info(f"Single-exon overlap threshold set to {self.overlap_threshold}")
        self.parser = InputParser()
        
    def build_junction_index(self, 
                            multi_exon_transcripts: Dict[str, MergedTranscriptInfo]) -> Dict[str, str]:
        """
        Build junction signature index for multi-exon transcripts
        
        Args:
            multi_exon_transcripts: Dictionary of collapsed multi-exon transcripts
            
        Returns:
            Dictionary mapping junction_signature -> transcript_id
        """
        junction_index = {}
        
        for tid, transcript in multi_exon_transcripts.items():
            if transcript.is_single_exon:
                continue
            
            # Use built-in method to get junction signature
            junction_sig = transcript.get_junction_signature()
            junction_index[junction_sig] = tid
        
        logger.info(f"Built junction index with {len(junction_index)} unique junction signatures")
        return junction_index
    
    def build_single_exon_index(self,
                                single_exon_transcripts: Dict[str, MergedTranscriptInfo]) -> Dict[Tuple[str, str], InterLap]:
        """
        Build InterLap index for single-exon transcripts
        
        Args:
            single_exon_transcripts: Dictionary of collapsed single-exon transcripts
            
        Returns:
            Dictionary mapping (chromosome, strand) -> InterLap object
        """
        coord_index = defaultdict(InterLap)
        transcript_count = 0
        
        for tid, transcript in single_exon_transcripts.items():
            if not transcript.is_single_exon:
                continue
            
            key = (transcript.chromosome, transcript.strand)
            coord_index[key].add((transcript.start, transcript.end, tid))
            transcript_count += 1
        
        logger.info(f"Built InterLap index for {transcript_count} single-exon transcripts")
        return coord_index
    
    def match_multi_exon_transcript(self,
                                   positive_transcript: MergedTranscriptInfo,
                                   junction_index: Dict[str, str]) -> Optional[str]:
        """
        Match multi-exon transcript by junction signature
        
        Args:
            positive_transcript: Positive transcript (MergedTranscriptInfo)
            junction_index: Junction index from collapsed transcripts
            
        Returns:
            Matched collapsed transcript ID, or None if no match
        """
        if positive_transcript.is_single_exon:
            return None
        
        # Use built-in method to get junction signature
        junction_sig = positive_transcript.get_junction_signature()
        
        # Look up in index
        if junction_sig in junction_index:
            # Return matched transcript ID
            return junction_index[junction_sig]
        
        return None
    
    def match_single_exon_transcript(self,
                                    positive_transcript: MergedTranscriptInfo,
                                    coord_index: Dict[Tuple[str, str], InterLap]) -> Optional[str]:
        """
        Match single-exon transcript by overlap ratio using InterLap
        
        Args:
            positive_transcript: Positive transcript (MergedTranscriptInfo)
            coord_index: InterLap index from collapsed transcripts
            
        Returns:
            Matched collapsed transcript ID, or None if no match
        """
        if not positive_transcript.is_single_exon:
            return None
        
        key = (positive_transcript.chromosome, positive_transcript.strand)
        
        if key not in coord_index:
            return None
        
        positive_start = positive_transcript.start
        positive_end = positive_transcript.end
        positive_length = positive_end - positive_start
        
        # Find best overlap using InterLap
        best_overlap_ratio = 0.0
        best_match = None
        
        for collapsed_start, collapsed_end, collapsed_id in coord_index[key].find((positive_start, positive_end)):
            # Calculate overlap
            overlap_start = max(positive_start, collapsed_start)
            overlap_end = min(positive_end, collapsed_end)
            
            if overlap_start >= overlap_end:
                continue
            
            overlap_length = overlap_end - overlap_start
            collapsed_length = collapsed_end - collapsed_start
            
            # Overlap ratio relative to shorter transcript
            min_length = min(positive_length, collapsed_length)
            overlap_ratio = overlap_length / min_length if min_length > 0 else 0.0
            
            if overlap_ratio > best_overlap_ratio:
                best_overlap_ratio = overlap_ratio
                best_match = collapsed_id
        
        # Return match if above threshold
        if best_overlap_ratio >= self.overlap_threshold:
            return best_match
        
        return None
    
    def identify_positives(self,
                          positive_gtf_file: str,
                          multi_exon_transcripts: Dict[str, MergedTranscriptInfo],
                          single_exon_transcripts: Dict[str, MergedTranscriptInfo]) -> Dict[str, Set[str]]:
        """
        Identify positive collapsed transcripts from positive GTF
        
        Args:
            positive_gtf_file: Path to positive GTF file with positive transcripts
            multi_exon_transcripts: Dictionary of collapsed multi-exon transcripts
            single_exon_transcripts: Dictionary of collapsed single-exon transcripts
            
        Returns:
            Dictionary with 'met' and 'set' keys containing matched transcript IDs
        """
        logger.info("="*60)
        logger.info("IDENTIFYING POSITIVE TRANSCRIPTS")
        logger.info("-"*60)
        logger.info(f"Positive GTF: {positive_gtf_file}")
        logger.info(f"Collapsed MET transcripts: {len(multi_exon_transcripts)}")
        logger.info(f"Collapsed SET transcripts: {len(single_exon_transcripts)}")
        
        # Build indices
        logger.info("Building indices...")
        junction_index = self.build_junction_index(multi_exon_transcripts)
        coord_index = self.build_single_exon_index(single_exon_transcripts)
        
        # Parse positive GTF and convert to MergedTranscriptInfo
        logger.info(f"Parsing positive GTF: {positive_gtf_file}")
        positive_transcripts_dict = self.parser.parse_multiple_gtf_files(
            [positive_gtf_file], 
            sample_ids=['positives'],
            log_stats=False
        )
        
        # Convert TranscriptInfo to MergedTranscriptInfo
        positive_transcripts = {}
        for tid, transcript in positive_transcripts_dict['positives'].items():
            merged_transcript = MergedTranscriptInfo(
                transcript_id=transcript.transcript_id,
                chromosome=transcript.chromosome,
                strand=transcript.strand,
                start=transcript.start,
                end=transcript.end,
                exons=transcript.exons,
                source_samples={'positives'},
                source_transcript_ids={tid}
            )
            positive_transcripts[tid] = merged_transcript
        
        logger.info(f"Loaded {len(positive_transcripts)} positive transcripts")
        
        # Match transcripts
        logger.info("Matching transcripts...")
        met_positives = set()
        set_positives = set()
        
        met_matched = 0
        set_matched = 0
        met_unmatched = 0
        set_unmatched = 0
        
        for positive_tid, positive_transcript in positive_transcripts.items():
            if not positive_transcript._validate_structure():
                logger.warning(f"Skipping invalid transcript: {positive_tid}")
                continue
            
            # Determine if multi-exon or single-exon
            is_multi_exon = not positive_transcript.is_single_exon
            
            if is_multi_exon:
                # Match multi-exon
                matched_id = self.match_multi_exon_transcript(positive_transcript, junction_index)
                if matched_id:
                    met_positives.add(matched_id)
                    met_matched += 1
                else:
                    met_unmatched += 1
                    logger.debug(f"MET unmatched: {positive_tid} ({positive_transcript.chromosome}:{positive_transcript.start}-{positive_transcript.end})")
            else:
                # Match single-exon
                matched_id = self.match_single_exon_transcript(positive_transcript, coord_index)
                if matched_id:
                    set_positives.add(matched_id)
                    set_matched += 1
                else:
                    set_unmatched += 1
                    logger.debug(f"SET unmatched: {positive_tid} ({positive_transcript.chromosome}:{positive_transcript.start}-{positive_transcript.end})")
        
        # Summary
        logger.info("-"*60)
        logger.info("MATCHING SUMMARY")
        logger.info("-"*60)
        logger.info(f"MET matched: {met_matched}")
        logger.info(f"MET unmatched: {met_unmatched}")
        logger.info(f"SET matched: {set_matched}")
        logger.info(f"SET unmatched: {set_unmatched}")
        logger.info(f"Total positive MET transcripts: {len(met_positives)}")
        logger.info(f"Total positive SET transcripts: {len(set_positives)}")
        logger.info("="*60)
        
        return {
            'met': met_positives,
            'set': set_positives
        }


def identify_positives_from_gtf(positive_gtf_file: str,
                                multi_exon_transcripts: Dict[str, MergedTranscriptInfo],
                                single_exon_transcripts: Dict[str, MergedTranscriptInfo],
                                overlap_threshold: float = 0.5) -> Dict[str, Set[str]]:
    """
    Match reference transcripts from a positive GTF to candidate transcripts.
    
    Args:
        positive_gtf_file: Path to positive GTF file with positive transcripts
        multi_exon_transcripts: Collapsed multi-exon transcripts
        single_exon_transcripts: Collapsed single-exon transcripts
        overlap_threshold: Overlap threshold for single-exon matching
        
    Returns:
        Dictionary with 'met' and 'set' keys containing positive transcript IDs
    """
    # Initialize identifier
    identifier = PositiveTranscriptIdentifier(
        single_exon_overlap_threshold=overlap_threshold
    )
    
    # Identify and return positives
    return identifier.identify_positives(
        positive_gtf_file,
        multi_exon_transcripts,
        single_exon_transcripts
    )
