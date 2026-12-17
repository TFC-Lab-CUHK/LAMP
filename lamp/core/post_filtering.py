"""
Post-filtering of scored transcripts with promoter motif detection.

This module performs post-filtering on transcripts after confidence classification.
Stage 1: Filters transcripts with relatively low expression within a locus
Stage 2: Identifies fragmented transcripts and checks for upstream promoter motifs
         to distinguish alternative promoters from degradation artifacts
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

from lamp.common.constants import (
    DEFAULT_ESCAPE_SCORE,
    DEFAULT_PROMOTER_DOWNSTREAM,
    DEFAULT_PROMOTER_UPSTREAM,
    DEFAULT_TSS_DISTANCE,
    EXON_BOUNDARY_TOLERANCE,
    PROMOTER_MOTIFS,
)
from lamp.common.model_io import load_model_bundle
from lamp.common.types import (
    FragmentRelationship,
    LocusMetrics,
    PromoterMotifs,
    TranscriptConfidence,
)
from lamp.common.utils import dataclass_dict_to_dataframe, natural_sort_key
from lamp.core.bagged_pu import validate_cutoff

logger = logging.getLogger(__name__)


class PromoterMotifScanner:
    """
    Scanner for conserved core promoter motifs.
    These motifs are highly conserved across vertebrates.
    """
    
    @classmethod
    def scan_sequence(cls, sequence: str, tss_position: int = DEFAULT_PROMOTER_UPSTREAM + 1) -> PromoterMotifs:
        """
        Scan sequence for conserved promoter motifs.
        
        Args:
            sequence: DNA sequence to scan (typically -250 to +50 relative to TSS)
            tss_position: Position of TSS in the sequence (default 251, based on DEFAULT_PROMOTER_UPSTREAM)
            
        Returns:
            PromoterMotifs object with detected motifs
        """
        if not sequence:
            return PromoterMotifs()
        
        sequence = sequence.upper()
        motifs = PromoterMotifs()
        
        for motif_name, motif_info in PROMOTER_MOTIFS.items():
            pattern = motif_info['pattern']
            pos_range = motif_info['position']
            
            # Define search region based on motif position
            start_pos = max(0, tss_position + pos_range[0])
            end_pos = min(len(sequence), tss_position + pos_range[1])
            
            if start_pos >= end_pos:
                continue
                
            search_region = sequence[start_pos:end_pos]
            
            # Search for motif using regex
            if re.search(pattern, search_region):
                motifs.motif_count += 1
                # Map motif names to flags
                flag_map = {
                    'TATA': 'tata_box', 'CAAT': 'caat_box', 'GC': 'gc_box',
                    'Initiator': 'initiator', 'DPE': 'dpe', 'BRE': 'tfiib_bre'
                }
                for key, attr in flag_map.items():
                    if key in motif_name:
                        setattr(motifs, attr, True)
                        break
        
        return motifs
    
    @classmethod
    def has_minimal_promoter(cls, motifs: PromoterMotifs, 
                            min_motifs: int = 2) -> bool:
        """
        Check if motifs constitute a minimal promoter.
        
        Args:
            motifs: PromoterMotifs object
            min_motifs: Minimum number of motifs required
            
        Returns:
            True if minimal promoter requirements are met
        """
        # Strong evidence: TATA box or Initiator
        if motifs.tata_box or motifs.initiator:
            return True
        
        # Alternative: multiple other motifs
        return motifs.motif_count >= min_motifs


class PromoterSequenceExtractor:
    """Extract promoter sequences from genome FASTA"""
    
    def __init__(self, genome_fasta: str):
        """
        Initialize with genome FASTA file
        
        Args:
            genome_fasta: Path to genome FASTA file
        """
        self.genome_fasta = genome_fasta
        self.genome_dict = {}
        self._load_genome()
    
    def _load_genome(self):
        """Load genome sequences into memory"""
        logger.info(f"Loading genome from {self.genome_fasta}")
        try:
            with open(self.genome_fasta) as handle:
                for record in SeqIO.parse(handle, "fasta"):
                    self.genome_dict[record.id] = record.seq
            logger.info(f"Loaded {len(self.genome_dict)} chromosomes")
        except Exception as e:
            logger.error(f"Failed to load genome: {e}")
            raise
    
    def extract_promoter_region(self, 
                               chromosome: str, 
                               transcript_start: int,
                               transcript_end: int,
                               strand: str,
                               upstream_size: int = DEFAULT_PROMOTER_UPSTREAM,
                               downstream_size: int = DEFAULT_PROMOTER_DOWNSTREAM) -> str:
        """
        Extract promoter region sequence around TSS.
        
        Args:
            chromosome: Chromosome name
            transcript_start: Transcript start position (1-based)
            transcript_end: Transcript end position (1-based)
            strand: Strand ('+' or '-')
            upstream_size: bp upstream of TSS (default 250)
            downstream_size: bp downstream of TSS (default 50)
            
        Returns:
            Extracted sequence (empty string if chromosome not found)
        """
        if chromosome not in self.genome_dict:
            logger.warning(f"Chromosome {chromosome} not found in genome")
            return ""
        
        chr_seq = self.genome_dict[chromosome]
        
        # Determine TSS and extract region
        if strand == '+':
            tss = transcript_start
            # Extract -upstream to +downstream relative to TSS (convert to 0-based)
            region_start = max(0, tss - upstream_size - 1)
            region_end = min(len(chr_seq), tss + downstream_size)
            region_seq = str(chr_seq[region_start:region_end])
        else:  # negative strand
            tss = transcript_end
            # For negative strand, extract and reverse complement
            region_start = max(0, tss - downstream_size - 1)
            region_end = min(len(chr_seq), tss + upstream_size)
            region_seq = str(chr_seq[region_start:region_end])
            region_seq = str(Seq(region_seq).reverse_complement())
        
        return region_seq


class PostFilter:
    """
    Post-filtering class with promoter motif detection for fragment validation.
    """
    PREDICTION_FILENAME = "lamp_prediction.tsv"
    
    def __init__(self,
                 model_path: str,
                 genome_fasta: str,
                 output_dir: str,
                 min_expr_frac: float = 0.05,
                 min_sample_diversity: float = 0.2,
                 fragment_expression_ratio: float = 0.1,
                 min_promoter_motifs: int = 1,
                 escape_score: float = DEFAULT_ESCAPE_SCORE,
                 met_cutoff: Optional[float] = None,
                 set_cutoff: Optional[float] = None):
        """
        Initialize PostFilter with filtering parameters.
        
        Args:
            model_path: Path to model files
            genome_fasta: Path to genome FASTA file for sequence extraction
            output_dir: Directory to save outputs
            min_expr_frac: Minimum expression relative to the locus's most-expressed transcript
            min_sample_diversity: Minimum sample diversity requirement
            fragment_expression_ratio: Maximum expression ratio for fragment vs parent
            min_promoter_motifs: Minimum number of motifs to consider as alternative promoter
            escape_score: Score at or above which a transcript skips post-filtering (default: 1.0)
            met_cutoff: Optional multi-exon confidence cutoff overriding the one stored in the model
            set_cutoff: Optional single-exon confidence cutoff overriding the one stored in the model
        """
        logger.info("Initializing PostFilter with promoter motif detection...")
        
        # import pretrained models
        models = load_model_bundle(model_path)
        set_model = models['set_model']
        met_model = models['met_model']

        # Stage 1 parameters
        self.escape_score = escape_score
        self.cutoff_met = met_model.performance_primary['optimal_threshold']
        self.cutoff_set = set_model.performance_primary['optimal_threshold']
        for name, value in (('met_cutoff', met_cutoff), ('set_cutoff', set_cutoff)):
            if value is not None:
                validate_cutoff(name, value)
        if met_cutoff is not None:
            self.cutoff_met = met_cutoff
        if set_cutoff is not None:
            self.cutoff_set = set_cutoff
        logger.info(f"Confidence cutoffs: MET {self.cutoff_met:.3f}, SET {self.cutoff_set:.3f}")
        self.min_expr_frac = min_expr_frac
        self.min_sample_diversity = min_sample_diversity

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Stage 2 parameters
        self.fragment_expression_ratio = fragment_expression_ratio
        self.min_promoter_motifs = min_promoter_motifs

        try:
            self.sequence_extractor = PromoterSequenceExtractor(genome_fasta)
        except Exception as e:
            raise ValueError(f"Could not load genome FASTA: {e}")

        self.motif_scanner = PromoterMotifScanner()
    
    def _build_transcript_metrics(self, pu_df: pd.DataFrame) -> Dict[str, TranscriptConfidence]:
        """
        Convert PU prediction DataFrame to TranscriptConfidence metrics.
        Keeps all transcripts but marks which ones meet the confidence cutoffs.
        
        Args:
            pu_df: DataFrame containing PU learning predictions
            
        Returns:
            Dictionary mapping transcript IDs to TranscriptConfidence objects
            for all transcripts (pass_confidence_filter set)
        """
        pu_metrics = {}
        
        for _, row in pu_df.iterrows():
            # Check if transcript meets the confidence cutoff of its transcript type
            cutoff = {'multi_exon': self.cutoff_met, 'single_exon': self.cutoff_set}.get(row['transcript_type'])
            meets_cutoff = cutoff is not None and row['confidence_score'] >= cutoff
            
            # Keep all transcripts, mark which ones passed the confidence filter
            pu_metrics[row['transcript_id']]  = TranscriptConfidence(
                transcript_id=row['transcript_id'],
                transcript_type=row['transcript_type'],
                confidence_score=row['confidence_score'],
                model_used=row['model_used'],
                length=row.get('length'),
                total_reads=row.get('total_reads'),
                num_samples_with_reads=row.get('num_samples_with_reads'),
                unique_map_ratio=row.get('unique_map_ratio'),
                pass_confidence_filter=meets_cutoff,
                pass_expression_filter=True if meets_cutoff else 'N/A',
                pass_truncation_filter=True if meets_cutoff else 'N/A'
            )

        return pu_metrics

    def calculate_locus_metrics(self, 
                               locus_groups: Dict[str, Any], 
                               pu_metrics: Dict[str, TranscriptConfidence]) -> Dict[str, LocusMetrics]:
        """
        Calculate expression metrics for each locus.
        Only considers transcripts that passed the confidence filter.
        
        Args:
            locus_groups: Dictionary mapping locus IDs to transcript ID sets/lists
            pu_metrics: Dictionary of transcript confidence metrics from PU prediction
            
        Returns:
            Dictionary mapping locus IDs to LocusMetrics objects
        """
        logger.info("Calculating locus expression metrics...")
        
        locus_metrics = {}
        
        for locus_id, transcript_ids in locus_groups.items():
            if not transcript_ids:
                continue
            
            # Handle both list and set inputs
            if isinstance(transcript_ids, list):
                transcript_ids = set(transcript_ids)
            
            # Calculate expression for each transcript that passed the confidence filter
            transcript_expressions = {}
            max_sample_count = 0
            
            for transcript_id in transcript_ids:
                if transcript_id in pu_metrics and pu_metrics[transcript_id].pass_confidence_filter:
                    transcript_expressions[transcript_id] = pu_metrics[transcript_id].total_reads
                    max_sample_count = max(max_sample_count, pu_metrics[transcript_id].num_samples_with_reads)
            
            if not transcript_expressions:
                continue
            
            # Find dominant transcript
            dominant_transcript = max(transcript_expressions.keys(), 
                                    key=lambda t: transcript_expressions[t])
            dominant_expression = transcript_expressions[dominant_transcript]
            
            locus_metrics[locus_id] = LocusMetrics(
                total_expression=sum(transcript_expressions.values()),
                dominant_transcript=dominant_transcript,
                dominant_expression=dominant_expression,
                transcript_expressions=transcript_expressions,
                locus_sample_count=max_sample_count,
                transcripts=transcript_ids
            )
        
        logger.info(f"Calculated metrics for {len(locus_metrics)} loci")
        return locus_metrics
    
    def apply_filtering(self, 
                       pu_df: pd.DataFrame, 
                       locus_groups: Dict[str, Any],
                       multi_exon_transcripts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Apply two-stage filtering with promoter motif detection.
        
        Args:
            pu_df: DataFrame of PU learning confidence metrics
            locus_groups: Dictionary mapping locus IDs to transcript sets/lists
            multi_exon_transcripts: Optional dictionary of transcript_id -> MergedTranscriptInfo
            
        Returns:
            Dict of transcript ID -> TranscriptConfidence with the expression and truncation flags updated;
            also written to lamp_prediction.tsv
        """

        pu_metrics = self._build_transcript_metrics(pu_df)
        updated_metrics = pu_metrics.copy()
        
        # ============================================================
        # STAGE 1: Expression and Sample Diversity Filtering
        # ============================================================
        logger.info("=== Expression and Sample Diversity Filtering ===")
        
        locus_metrics = self.calculate_locus_metrics(locus_groups, updated_metrics)
        
        exp_filter_count = 0
        transcript_survivors = set()
        
        for locus_id, transcript_ids in locus_groups.items():
            if not transcript_ids:
                continue
            
            if isinstance(transcript_ids, list):
                transcript_ids = set(transcript_ids)
            
            locus_data = locus_metrics.get(locus_id)
            if not locus_data:
                continue
            
            for transcript_id in transcript_ids:
                if transcript_id not in updated_metrics:
                    continue
                
                pu_record = updated_metrics[transcript_id]

                # Only filter transcripts that passed the confidence filter
                if not pu_record.pass_confidence_filter:
                    continue

                # skip filtering for very high confidence transcripts
                if pu_record.confidence_score >= self.escape_score:
                    continue

                transcript_expression = pu_record.total_reads
                transcript_sample_count = pu_record.num_samples_with_reads
                
                relative_expression = (transcript_expression / locus_data.dominant_expression 
                                     if locus_data.dominant_expression > 0 else 0)
                
                if isinstance(self.min_sample_diversity, float) and 0 < self.min_sample_diversity < 1:
                    relative_diversity = (transcript_sample_count / locus_data.locus_sample_count 
                                        if locus_data.locus_sample_count > 0 else 0)
                else:
                    relative_diversity = transcript_sample_count
                
                if (relative_expression < self.min_expr_frac and 
                    relative_diversity < self.min_sample_diversity):
                    updated_metrics[transcript_id].pass_expression_filter = False
                    exp_filter_count += 1
                else:
                    transcript_survivors.add(transcript_id)
        
        logger.info(f"Expression filtering complete: {exp_filter_count} transcripts filtered")
        logger.info(f"Low-confidence survivors: {len(transcript_survivors)}")
        
        # ============================================================
        # STAGE 2: Fragment Detection with Promoter Motif Checking
        # ============================================================
        if multi_exon_transcripts is None:
            logger.info("Fragmentation checking skipped: No multi_exon_transcripts data provided")
            self._write_predictions(updated_metrics)
            return updated_metrics
        
        logger.info("=== Fragment Detection with Promoter Motif Analysis ===")
        
        truncated_ids = set()
        
        for locus_id, transcript_ids in locus_groups.items():
            if isinstance(transcript_ids, list):
                transcript_ids = set(transcript_ids)
            
            # Only check low-confidence multi-exon transcripts that passed the confidence filter
            locus_survivors = []
            for tid in transcript_ids:
                if (tid in transcript_survivors and 
                    tid in multi_exon_transcripts and 
                    tid in updated_metrics and 
                    updated_metrics[tid].pass_confidence_filter):
                    transcript_info = multi_exon_transcripts[tid]
                    if hasattr(transcript_info, 'exons') and len(transcript_info.exons) > 1:
                        locus_survivors.append(tid)
            
            if len(locus_survivors) < 2:
                continue
            
            # Find fragments in this locus
            locus_fragments = self._identify_fragments_in_locus(
                locus_survivors,
                multi_exon_transcripts,
                updated_metrics
            )

            for fragment_id in locus_fragments:
                truncated_ids.add(fragment_id)
                # flag as truncated
                if fragment_id in updated_metrics:
                    updated_metrics[fragment_id].pass_truncation_filter = False
        
        logger.info(f"Fragmentation checking complete: {len(truncated_ids)} fragments removed (truncated)")
        
        # ============================================================
        # SUMMARY
        # ============================================================
        logger.info("-" * 60)
        logger.info("Post-filtering Summary:")
        logger.info(f"{exp_filter_count} filtered by expression")
        logger.info(f"{len(truncated_ids)} fragments removed")
        
        self._write_predictions(updated_metrics)
        return updated_metrics

    def _write_predictions(self, metrics: Dict[str, Any]) -> None:
        """Write per-transcript scores and filter decisions, sorted by transcript ID."""
        output_file = self.output_dir / self.PREDICTION_FILENAME
        metrics_df = dataclass_dict_to_dataframe(metrics)
        order = sorted(range(len(metrics_df)), key=lambda i: natural_sort_key(metrics_df["transcript_id"].iat[i]))
        metrics_df.iloc[order].to_csv(output_file, sep='\t', index=False)
        logger.info(f"Transcript confidence prioritization saved to {output_file}")
    
    def _identify_fragments_in_locus(self,
                                    transcript_ids: List[str],
                                    multi_exon_transcripts: Dict[str, Any],
                                    pu_metrics: Dict[str, Any]) -> set:
        """
        Identify fragments and check for promoter motifs.
        
        Returns:
            Set of fragment transcript IDs
        """
        fragments_to_drop = set()
        junction_cache = self._build_junction_cache(transcript_ids, multi_exon_transcripts)
        
        # Compare transcript pairs
        for i in range(len(transcript_ids)):
            for j in range(i + 1, len(transcript_ids)):
                t1_id = transcript_ids[i]
                t2_id = transcript_ids[j]
                
                t1_info = multi_exon_transcripts[t1_id]
                t2_info = multi_exon_transcripts[t2_id]
                
                # Must be same chromosome and strand
                if t1_info.chromosome != t2_info.chromosome or t1_info.strand != t2_info.strand:
                    continue
                
                # Check fragment relationship
                relationship = self._check_fragment_relationship(
                    t1_info, t2_info, t1_id, t2_id, junction_cache
                )
                
                if relationship:
                    fragment_id = relationship.fragment_id
                    fragment_info = multi_exon_transcripts[fragment_id]
                    
                    if relationship.truncation_confidence == 3:
                        # High confidence truncation, remove directly
                        fragments_to_drop.add(fragment_id)
                    elif relationship.truncation_confidence == 2:
                        # Medium confidence, validate with promoter and expression
                        if self._should_remove_fragment(fragment_info, fragment_id, relationship.parent_id, pu_metrics):
                            fragments_to_drop.add(fragment_id)

        return fragments_to_drop
    
    def _check_fragment_relationship(self,
                                    t1_info: Any,
                                    t2_info: Any,
                                    t1_id: str,
                                    t2_id: str,
                                    junction_cache: Dict[str, List[Tuple[int, int]]]) -> Optional[FragmentRelationship]:
        """
        Check if one transcript is a fragment of another.
        Fragment must have SEQUENTIAL junctions matching parent.
        """
        j1 = junction_cache[t1_id]
        j2 = junction_cache[t2_id]
        
        # Check if j2 is sequential subset of j1
        is_sequential, start_idx, end_idx = self._check_sequential_containment(j1, j2)
        if is_sequential:
            parent_info, parent_id = t1_info, t1_id
            fragment_info, fragment_id = t2_info, t2_id
            junction_match_ratio = len(j2) / len(j1) if j1 else 0
        else:
            # Check if j1 is sequential subset of j2
            is_sequential, start_idx, end_idx = self._check_sequential_containment(j2, j1)
            if is_sequential:
                parent_info, parent_id = t2_info, t2_id
                fragment_info, fragment_id = t1_info, t1_id
                junction_match_ratio = len(j1) / len(j2) if j2 else 0
            else:
                return None  # No sequential relationship
        
        # Assess truncation confidence
        truncation_confidence = self._assess_truncation_confidence(
            parent_info, fragment_info, start_idx, end_idx
        )

        return FragmentRelationship(
            parent_id=parent_id,
            fragment_id=fragment_id,
            junction_start_index=start_idx,
            junction_end_index=end_idx,
            junction_match_ratio=junction_match_ratio,
            truncation_confidence=truncation_confidence
        )
    
    def _check_sequential_containment(self, 
                                     parent_junctions: List[Tuple[int, int]],
                                     fragment_junctions: List[Tuple[int, int]]) -> Tuple[bool, int, int]:
        """
        Check if fragment junctions are sequentially contained within parent junctions.
        
        Returns:
            Tuple of (is_sequential, start_index, end_index)
        """
        if not fragment_junctions or not parent_junctions:
            return False, -1, -1
        
        frag_len = len(fragment_junctions)
        # Try to find sequential match starting at each position
        for start_idx in range(len(parent_junctions) - frag_len + 1):
            if parent_junctions[start_idx:start_idx + frag_len] == fragment_junctions:
                return True, start_idx, start_idx + frag_len - 1
        
        return False, -1, -1
    
    def _assess_truncation_confidence(self, 
                                      parent_info: Any,
                                      fragment_info: Any,
                                      junction_start_index: int,
                                      junction_end_index: int) -> int:
        """
        Assess if fragment is missing 5' exons (potential degradation).
        
        Returns:
            1: Not truncated
            2: Medium confidence - requires promoter/expression validation
            3: High confidence - capped at exon boundary, remove directly
        """
        parent_exons = parent_info.exons
        fragment_exons = fragment_info.exons
        is_positive_strand = parent_info.strand == '+'
        
        # Check if missing entire exons
        if is_positive_strand and junction_start_index == 0:
            return 1  # Starts at first junction
        if not is_positive_strand and junction_end_index == len(parent_exons) - 2:
            return 1  # Ends at last junction
        
        # Calculate distances based on strand
        if is_positive_strand:
            boundary_distance = fragment_exons[0].start - parent_exons[junction_start_index].start
            tss_distance = fragment_exons[0].start - parent_exons[0].start
        else:
            boundary_distance = parent_exons[junction_end_index + 1].end - fragment_exons[-1].end
            tss_distance = parent_exons[-1].end - fragment_exons[-1].end
        
        # Assess confidence based on distances
        if boundary_distance >= -EXON_BOUNDARY_TOLERANCE:
            return 3  # Capped right at boundary
        elif tss_distance > DEFAULT_TSS_DISTANCE:
            return 2  # Far from parent TSS
        else:
            return 1  # Not truncated    
    def _build_junction_cache(self, 
                             transcript_ids: List[str],
                             multi_exon_transcripts: Dict[str, Any]) -> Dict[str, List[Tuple[int, int]]]:
        """Build cache of junctions for each transcript."""
        return {
            tid: [(exons[i].end, exons[i+1].start) for i in range(len(exons) - 1)]
            for tid in transcript_ids
            if (exons := multi_exon_transcripts[tid].exons)
        }
    
    def _calculate_expression_ratio(self, fragment_id: str, parent_id: str, pu_metrics: Dict[str, Any]) -> float:
        """Calculate expression ratio between fragment and parent."""
        fragment_reads = pu_metrics[fragment_id].total_reads
        parent_reads = pu_metrics[parent_id].total_reads
        return fragment_reads / parent_reads if parent_reads > 0 else 0
    
    def _should_remove_fragment(self, 
                               fragment_info: Any,
                               fragment_id: str,
                               parent_id: str,
                               pu_metrics: Dict[str, Any]) -> bool:
        """Determine if medium-confidence fragment should be removed based on promoter and expression."""
        # Extract and scan promoter region
        region_seq = self.sequence_extractor.extract_promoter_region(
            fragment_info.chromosome, fragment_info.start, 
            fragment_info.end, fragment_info.strand
        )
        
        if not region_seq:
            return False
        
        # Check for promoter motifs
        motifs = self.motif_scanner.scan_sequence(region_seq)
        if self.motif_scanner.has_minimal_promoter(motifs, self.min_promoter_motifs):
            return False  # Has promoter, likely alternative TSS
        
        # No promoter, check expression support
        expr_ratio = self._calculate_expression_ratio(fragment_id, parent_id, pu_metrics)
        return expr_ratio < self.fragment_expression_ratio            
