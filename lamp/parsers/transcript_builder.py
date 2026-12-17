"""
Build transcript objects from parsed GTF data
"""

import logging
from collections import Counter, defaultdict
from typing import Dict

from lamp.common.types import ExonInfo, TranscriptInfo
from lamp.common.utils import open_text
from lamp.parsers.gtf_line_parser import GTFLineParser

logger = logging.getLogger(__name__)

class TranscriptBuilder:
    """Build TranscriptInfo objects from parsed GTF lines"""
    
    def __init__(self):
        self.line_parser = GTFLineParser()
        self.stats = defaultdict(int)
        self.skipped = Counter()
    
    def build_transcripts_from_gtf(self, gtf_file: str, sample_id: str) -> Dict[str, TranscriptInfo]:
        """
        Build transcripts from GTF file
        
        Args:
            gtf_file: Path to GTF file
            sample_id: Sample identifier
            
        Returns:
            Dictionary of transcript_id -> TranscriptInfo
        """
        logger.info(f"Building transcripts from {gtf_file} (sample: {sample_id})")
        
        # Reset stats
        self.stats.clear()
        self.skipped.clear()
        
        # Temporary storage for building transcripts
        transcript_data = defaultdict(dict)
        transcript_exons = defaultdict(list)
        locations = defaultdict(set)  # (chromosome, strand) of every line of a transcript
        
        try:
            with open_text(gtf_file) as f:
                for line_num, line in enumerate(f, 1):
                    if line.startswith('#') or not line.strip():
                        continue

                    
                    # Parse line
                    parsed = self.line_parser.parse_line(line.strip(), line_num)
                    if not parsed:
                        continue
                    
                    feature_type = parsed['feature']
                    attributes = parsed['attributes']
                    
                    # Only process transcript and exon features
                    if not self.line_parser.is_target_feature(feature_type):
                        continue
                    
                    # Extract transcript ID
                    transcript_id = attributes.get('transcript_id')
                    if not transcript_id:
                        if 'ID=' in line or 'Parent=' in line:
                            self.stats['gff3_lines'] += 1
                        continue
                    locations[transcript_id].add((parsed['seqname'], parsed['strand']))
                    
                    # Transcript-level lines ('transcript' or 'mRNA')
                    if feature_type == 'transcript' or feature_type == 'mRNA':
                        transcript_data[transcript_id] = {
                            'chromosome': parsed['seqname'],
                            'strand': parsed['strand'],
                            'start': parsed['start'],
                            'end': parsed['end'],
                            'gene_id': attributes.get('gene_id'),
                            'gene_name': attributes.get('gene_name')
                        }
                    
                    # Handle exon features
                    elif feature_type == 'exon':
                        try:
                            exon = ExonInfo(parsed['start'], parsed['end'])
                            transcript_exons[transcript_id].append(exon)
                            
                            # Extract/update transcript metadata from exon line
                            # This handles GTFs that only contain exon lines
                            if transcript_id not in transcript_data:
                                transcript_data[transcript_id] = {
                                    'chromosome': parsed['seqname'],
                                    'strand': parsed['strand'],
                                    'start': parsed['start'],
                                    'end': parsed['end'],
                                    'gene_id': attributes.get('gene_id'),
                                    'gene_name': attributes.get('gene_name')
                                }
                            else:
                                # Update start/end to encompass all exons
                                transcript_data[transcript_id]['start'] = min(
                                    transcript_data[transcript_id]['start'],
                                    parsed['start']
                                )
                                transcript_data[transcript_id]['end'] = max(
                                    transcript_data[transcript_id]['end'],
                                    parsed['end']
                                )
                        except ValueError as e:
                            logger.warning(f"Line {line_num}: Invalid exon: {e}")
        
        except Exception as e:
            logger.error(f"Error reading GTF file: {e}")
            raise
        
        # Build final transcript objects
        transcripts = {}
        for transcript_id, data in transcript_data.items():
            exons = transcript_exons.get(transcript_id, [])
            
            if not exons:
                self.stats['transcripts_no_exons'] += 1
                continue
            if len(locations[transcript_id]) > 1:
                self.skipped['on several chromosomes or strands'] += 1
                continue
            if data['strand'] not in ('+', '-'):
                self.skipped['without a strand'] += 1
                continue
            unique = sorted({(exon.start, exon.end) for exon in exons})  # repeated exon lines are read once
            if any(left[1] >= right[0] for left, right in zip(unique, unique[1:])):
                self.skipped['with overlapping exons'] += 1
                continue
            exons = [ExonInfo(start, end) for start, end in unique]
            
            try:
                transcript = TranscriptInfo(
                    transcript_id=transcript_id,
                    sample_id=sample_id,
                    chromosome=data['chromosome'],
                    strand=data['strand'],
                    start=data['start'],
                    end=data['end'],
                    exons=exons,
                    gene_id=data.get('gene_id'),
                    gene_name=data.get('gene_name')
                )
                
                if transcript.is_valid:
                    transcripts[transcript_id] = transcript
                    self.stats['valid_transcripts'] += 1
                else:
                    logger.warning(f"Invalid transcript {transcript_id}: {transcript.validation_errors}")
                    self.stats['invalid_transcripts'] += 1
                    
            except Exception as e:
                logger.error(f"Error creating transcript {transcript_id}: {e}")
                continue
        
        self._log_stats(sample_id)
        return transcripts
    
    def _log_stats(self, sample_id: str):
        """Log building statistics"""
        logger.info(f"Transcript building stats for {sample_id}:")
        logger.info(f"  Valid transcripts: {self.stats['valid_transcripts']}")
        if self.skipped['without a strand']:
            logger.info(f"{sample_id}: skipped {self.skipped['without a strand']} transcripts without a strand "
                        "(+ or -)")
        structural = [f"{n} {reason}" for reason, n in self.skipped.items() if reason != 'without a strand' and n]
        if structural:
            logger.warning(f"{sample_id}: skipped transcripts {', '.join(structural)}")
        
        if self.stats['invalid_transcripts'] > 0:
            logger.warning(f"  Invalid transcripts: {self.stats['invalid_transcripts']}")
        if self.stats['transcripts_no_exons'] > 0:
            logger.warning(f"  Transcripts without exons: {self.stats['transcripts_no_exons']}")
    
