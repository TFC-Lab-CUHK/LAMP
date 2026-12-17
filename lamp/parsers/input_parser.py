"""
Main input parser wrapper that combines all components
Focuses on parsing GTF files and returning transcript collections for merging
"""

import logging
from typing import Dict, List, Optional

from lamp.common.types import TranscriptInfo
from lamp.common.utils import resolve_sample_ids
from lamp.parsers.transcript_builder import TranscriptBuilder

logger = logging.getLogger(__name__)

class InputParser:
    """Main parser that coordinates all input parsing components"""
    
    def __init__(self):
        self.transcript_builder = TranscriptBuilder()
    
    def parse_multiple_gtf_files(self, gtf_files: List[str], 
                                sample_ids: Optional[List[str]] = None,
                                log_stats: bool = True) -> Dict[str, Dict[str, TranscriptInfo]]:
        """
        Parse multiple GTF files and return transcript collections
        
        Args:
            gtf_files: List of GTF file paths
            sample_ids: Optional list of sample identifiers
            log_stats: Whether to log parsing statistics
            
        Returns:
            Dictionary of sample_id -> {transcript_id: TranscriptInfo}
        """
        logger.info(f"Starting to parse {len(gtf_files)} GTF files")
        
        sample_ids = resolve_sample_ids(gtf_files, sample_ids)
        
        all_transcripts = {}
        overall_stats = {
            'total_files': len(gtf_files),
            'total_transcripts': 0,
            'files_processed': 0
        }
        
        # Parse each file
        for gtf_file, sample_id in zip(gtf_files, sample_ids):
            logger.info(f"Processing {gtf_file} as {sample_id}")
            
            try:
                # Build transcripts from GTF
                transcripts = self.transcript_builder.build_transcripts_from_gtf(gtf_file, sample_id)
                if not transcripts:
                    logger.warning(f"{sample_id}: no transcripts read from {gtf_file}{self._format_hint()}")

                # Store results
                all_transcripts[sample_id] = transcripts
                
                # Update overall statistics
                overall_stats['total_transcripts'] += len(transcripts)
                overall_stats['files_processed'] += 1
                    
            except Exception as e:
                logger.error(f"Failed to parse {gtf_file}: {e}")
                raise
        
        # Log overall statistics
        if log_stats:
            self._log_overall_stats(overall_stats)
        if overall_stats['total_transcripts'] == 0:
            raise ValueError(f"No transcripts could be read from the GTF files{self._format_hint()}")

        return all_transcripts

    def _format_hint(self) -> str:
        """Why the last file gave no transcripts, if recognisable."""
        if self.transcript_builder.stats['gff3_lines']:
            return " (it looks like GFF3; LAMP reads GTF: convert it, e.g. with `gffread -T`)"
        return " (LAMP reads exon lines with a transcript_id attribute and a + or - strand)"
    
    def _log_overall_stats(self, stats: Dict):
        """Log overall parsing statistics"""
        logger.info("-" * 60)
        logger.info("OVERALL PARSING SUMMARY")
        logger.info("-" * 60)
        logger.info(f"Successfully parsed {stats['files_processed']}/{stats['total_files']}")
        logger.info(f"Total transcripts collected: {stats['total_transcripts']}")
