"""
Transcript GTF Writer
Outputs only high-confidence single-exon and multi-exon transcripts to GTF format
"""

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

# Import from common package
from lamp.common.types import ExonInfo, GTFEntry
from lamp.common.utils import (
    create_gtf_exon_entry,
    create_gtf_transcript_entry,
    format_gtf_line,
)

logger = logging.getLogger(__name__)

# A refined 3' end closer than this to the last splice junction is not used: such read-end clusters come from reads
# of other isoforms that align up to the shared junction and are clipped there, not from a polyadenylation site.
MIN_TERMINAL_EXON_LENGTH = 30


class GTFWriter:
    """Write transcripts to GTF format"""

    def __init__(self, output_file: Path, label: str = 'LAMP'):
        """
        Initialize GTF writer

        Args:
            output_file: Output GTF file path
            label: Prefix label for transcript IDs (default: "LAMP")
        """
        self.label = label
        self.output_file = output_file
        self.source = "LAMP"
        
    def _extract_locus_id(self, transcript_id: str) -> str:
        """Extract locus ID from transcript ID (e.g., LAMP.12.1 -> LAMP.12)."""
        parts = transcript_id.split('.')
        return '.'.join(parts[:2]) if len(parts) >= 2 else transcript_id
    
    def _group_and_sort_transcripts(self, apa_results: Dict) -> Dict[str, List[str]]:
        """Group transcripts by locus and sort by transcript number.
        
        Args:
            apa_results: Dictionary mapping transcript_id to APA info
            
        Returns:
            Dictionary mapping locus_id to sorted list of transcript IDs
        """
        locus_groups = defaultdict(list)
        
        for transcript_id in apa_results:
            locus_id = self._extract_locus_id(transcript_id)
            locus_groups[locus_id].append(transcript_id)
        
        # Sort loci by locus number, then sort transcripts within each locus
        return {
            locus_id: sorted(transcripts, key=lambda t: int(t.split('.')[-1]))
            for locus_id, transcripts in sorted(
                locus_groups.items(),
                key=lambda x: int(x[0].split('.')[1])
            )
        }
    
    def create_gtf_entries(self, transcript_id: str, transcript_info, sample_count: int) -> List[GTFEntry]:
        """Create GTF entries for a transcript (handles both single and multi-exon)."""
        entries = [create_gtf_transcript_entry(
            transcript_id, transcript_info, self.source,
            extra_attributes={"n_samples": sample_count}
        )]
        
        # Add exon entries
        exons = transcript_info.exons if hasattr(transcript_info, 'exons') and transcript_info.exons else [
            ExonInfo(transcript_info.start, transcript_info.end)
        ]
        
        for exon_num, exon in enumerate(exons, 1):
            entries.append(create_gtf_exon_entry(
                transcript_id, transcript_info, exon, exon_num, self.source
            ))
        
        return entries
    
    def _calculate_genomic_tes(self, dominant_termination: int, transcript_info, junction_mapping=None) -> Optional[int]:
        """Calculate genomic TES coordinate from transcript-level position."""
        if len(transcript_info.exons) == 1:
            # Single-exon: direct conversion
            if transcript_info.strand == '+':
                return transcript_info.start + dominant_termination - 1
            else:
                return transcript_info.end - dominant_termination + 1
        else:
            # Multi-exon: use junction mapping
            distance_from_last_junction = dominant_termination - junction_mapping.right_transcript_pos
            
            if distance_from_last_junction < 0:
                logger.warning(f"TES {dominant_termination} upstream of last junction, skipping")
                return None
            if distance_from_last_junction + 1 < MIN_TERMINAL_EXON_LENGTH:
                return None  # would leave a terminal exon stub; keep the assembled end
            
            if transcript_info.strand == '+':
                return junction_mapping.right_genomic_pos + distance_from_last_junction
            else:
                return junction_mapping.left_genomic_pos - distance_from_last_junction
    
    def update_transcript_boundaries(self, dominant_termination: int, transcript_info, junction_mapping=None):
        """Update transcript boundaries with refined TES position.
        
        Args:
            dominant_termination: Dominant termination site in transcript coordinates
            transcript_info: Transcript information object
            junction_mapping: Junction coordinate mappings (for multi-exon only)
            
        Returns:
            Updated transcript_info object
        """
        genomic_tes = self._calculate_genomic_tes(dominant_termination, transcript_info, junction_mapping)
        
        if genomic_tes:
            if transcript_info.strand == '+':
                transcript_info.exons[-1].end = genomic_tes
                transcript_info.end = genomic_tes
            else:
                transcript_info.exons[0].start = genomic_tes
                transcript_info.start = genomic_tes
        
        return transcript_info
    
    def _process_transcript(self, old_tid: str, new_tid: str,
                           multi_exon_transcripts: Dict, single_exon_transcripts: Dict,
                           pu_confidence: Dict, apa_results: Dict, boundary_junc_ref: Dict) -> List[GTFEntry]:
        """Process a single transcript and return GTF entries."""
        if old_tid in multi_exon_transcripts:
            transcript_info = multi_exon_transcripts[old_tid]
            sample_count = pu_confidence[old_tid].num_samples_with_reads
            updated_info = self.update_transcript_boundaries(
                apa_results[old_tid].dominant_termination,
                transcript_info,
                boundary_junc_ref[old_tid]
            )
        elif old_tid in single_exon_transcripts:
            transcript_info = single_exon_transcripts[old_tid]
            sample_count = len(transcript_info.source_samples)
            updated_info = self.update_transcript_boundaries(
                apa_results[old_tid].dominant_termination,
                transcript_info
            )
        else:
            return []
        
        return self.create_gtf_entries(new_tid, updated_info, sample_count)
    
    def write_gtf(self, multi_exon_transcripts: Dict, single_exon_transcripts: Dict,
                 pu_confidence: Dict, apa_results: Dict, boundary_junc_ref: Dict) -> str:
        """Write high-confidence transcripts to GTF file.
        
        Args:
            multi_exon_transcripts: Multi-exon transcript information
            single_exon_transcripts: Single-exon transcript information
            pu_confidence: PU learning confidence scores
            apa_results: APA results with dominant termination sites
            boundary_junc_ref: Junction coordinate mappings
            
        Returns:
            Path to output GTF file
        """
        sorted_loci = self._group_and_sort_transcripts(apa_results)
        all_entries = []
        
        # Process each locus and renumber transcripts
        for locus_idx, (_, transcripts) in enumerate(sorted_loci.items(), 1):
            locus_id = f"{self.label}.{locus_idx}"
            
            for transcript_idx, old_tid in enumerate(transcripts, 1):
                new_tid = f"{locus_id}.{transcript_idx}"
                entries = self._process_transcript(
                    old_tid, new_tid, multi_exon_transcripts, single_exon_transcripts,
                    pu_confidence, apa_results, boundary_junc_ref
                )
                all_entries.extend(entries)
        
        # Write to file
        with open(self.output_file, 'w') as f:
            for entry in all_entries:
                f.write(format_gtf_line(entry))
        
        return str(self.output_file)
