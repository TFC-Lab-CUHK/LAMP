"""
Shared data types for the LAMP pipeline.

Dataclasses used across several modules are defined here.

Classes:
    ExonInfo: Exon coordinate information (1-based)
    TranscriptInfo: Complete transcript information from GTF parsing
    MergedTranscriptInfo: Merged/collapsed transcript information
    ReadInfo: Per-read alignment and quality information
    JunctionBounds: Splice junction boundaries for full-length detection
    StreamingTranscriptStats: Streaming statistics for transcript analysis
    GTFEntry: Single GTF file entry
    TranscriptConfidence: PU learning confidence assessment results
    LocusMetrics: Locus-level expression metrics
    FragmentRelationship: Parent-fragment relationship information
    PromoterMotifs: Core promoter motif detection results
    ApaStats: Alternative polyadenylation statistics
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

# ============================================================================
# Genomic Structure Models
# ============================================================================

@dataclass
class ExonInfo:
    """
    Exon coordinate information.
    
    Attributes:
        start: 1-based start coordinate
        end: 1-based end coordinate (inclusive)
    """
    start: int  # 1-based
    end: int    # 1-based

@dataclass
class TranscriptInfo:
    """
    Complete transcript information from GTF parsing.
    
    Attributes:
        transcript_id: Unique transcript identifier
        chromosome: Chromosome/contig name
        strand: Strand ('+' or '-')
        start: Transcript start (1-based)
        end: Transcript end (1-based, inclusive)
        exons: List of exon coordinates
        sample_id: Source sample identifier
        gene_id: Gene identifier from GTF (optional)
        gene_name: Gene name from GTF (optional)
    """
    transcript_id: str
    sample_id: str
    chromosome: str
    strand: str
    start: int
    end: int
    exons: List[ExonInfo] = field(default_factory=list)
    gene_id: Optional[str] = None
    gene_name: Optional[str] = None
    
    # Validation
    is_valid: bool = True
    validation_errors: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        """Validate and sort exons"""
        self.validate_coordinates()
        self.sort_exons()
    
    def validate_coordinates(self) -> bool:
        """Basic coordinate validation"""
        self.validation_errors = []
        self.is_valid = True
        
        if self.start > self.end:
            self.validation_errors.append(f"Invalid transcript coordinates: {self.start} > {self.end}")
            self.is_valid = False
        
        if self.strand not in ['+', '-']:
            self.validation_errors.append(f"Invalid strand: {self.strand}")
            self.is_valid = False
        
        if not self.exons:
            self.validation_errors.append("No exons found")
            self.is_valid = False
            return self.is_valid
        
        # Validate exons
        for i, exon in enumerate(self.exons):
            if exon.start < self.start or exon.end > self.end:
                self.validation_errors.append(f"Exon {i+1} outside transcript bounds")
                self.is_valid = False
        
        return self.is_valid
    
    def sort_exons(self):
        """Sort exons by start position"""
        self.exons.sort(key=lambda x: x.start)

@dataclass
class MergedTranscriptInfo:
    """
    Merged/collapsed transcript information.
    
    Represents transcripts that have been merged across samples,
    tracking source information and computed properties.
    
    Attributes:
        transcript_id: Unique merged transcript identifier
        chromosome: Chromosome/contig name
        strand: Strand ('+' or '-')
        start: Transcript start (1-based)
        end: Transcript end (1-based, inclusive)
        exons: List of exon coordinates
        source_samples: Set of source sample IDs
        source_transcript_ids: Set of source transcript IDs
    """
    transcript_id: str
    chromosome: str
    strand: str
    start: int  # 1-based
    end: int    # 1-based
    exons: List[ExonInfo] = field(default_factory=list)
    source_samples: Set[str] = field(default_factory=set)
    source_transcript_ids: Set[str] = field(default_factory=set)

    def __post_init__(self):
        """Sort exons by start."""
        if self.exons:
            self.exons.sort(key=lambda x: x.start)

    def _validate_structure(self) -> bool:
        """Validate transcript structure."""
        if not self.exons:
            return False
        for i in range(len(self.exons) - 1):
            if self.exons[i].end >= self.exons[i + 1].start:
                return False
        return True

    @property
    def exon_count(self) -> int:
        """Number of exons."""
        return len(self.exons)
    
    @property
    def length(self) -> int:
        """Transcript length."""
        return sum(exon.end - exon.start + 1 for exon in self.exons)

    @property
    def is_single_exon(self) -> bool:
        """Whether transcript has a single exon."""
        return self.exon_count == 1

    @property
    def sample_count(self) -> int:
        """Number of source samples."""
        return len(self.source_samples)
    
    def get_junction_signature(self) -> str:
        """Get junction signature for comparison"""
        if self.is_single_exon:
            return f"{self.chromosome}:{self.strand}:single_exon"
        
        junctions = []
        for i in range(len(self.exons) - 1):
            donor = self.exons[i].end
            acceptor = self.exons[i + 1].start
            junctions.append(f"{donor}-{acceptor}")
        
        return f"{self.chromosome}:{self.strand}:" + "|".join(junctions)
    
    def calculate_overlap_ratio(self, other: 'MergedTranscriptInfo') -> float:
        """Calculate overlap ratio with another transcript (for single-exon)"""
        if not (self.is_single_exon and other.is_single_exon):
            return 0.0
        
        if self.chromosome != other.chromosome or self.strand != other.strand:
            return 0.0
        
        # Calculate overlap
        overlap_start = max(self.start, other.start)
        overlap_end = min(self.end, other.end)
        
        if overlap_start >= overlap_end:
            return 0.0
        
        overlap_length = overlap_end - overlap_start
        
        return overlap_length / min(self.end - self.start, other.end - other.start)
    
    def __str__(self):
        return f"MergedTranscript({self.transcript_id}, {self.chromosome}:{self.start}-{self.end}, {self.exon_count} exons, {self.sample_count} samples)"
    
# ============================================================================
# Read Alignment Models
# ============================================================================

@dataclass
class ReadInfo:
    """
    Comprehensive per-read alignment and quality information.
    
    Attributes:
        read_id: Unique read identifier
        transcript_id: Target transcript identifier
        sample_name: Source sample name
        read_length: Total read length including clipped bases
        aligned_length: Number of aligned bases
        read_start: 1-based start position on transcript
        read_end: 1-based end position on transcript (inclusive)
        mapq: Mapping quality score
        is_unique: Whether mapping is unique (MAPQ > 0)
        mismatch_rate: Mismatch rate (NM / aligned_length)
        clip_5p_length: 5' clipping length
        clip_3p_length: 3' clipping length
        clip_length: Total clipping length
        clip_3p_frac: 3' clip fraction
        clip_5p_frac: 5' clip fraction
        clip_frac: Total clip fraction
        aligned_frac: Aligned fraction of read
        has_large_internal_indel: Whether large internal indels exist
        num_internal_indel: Number of internal indels
        num_large_internal_indel: Number of large internal indels
        large_internal_indel_frac: Fraction of large internal indels
    """
    read_id: str
    transcript_id: str
    sample_name: str
    
    # Basic info
    read_length: int
    aligned_length: int
    
    # Position info
    read_start: int  # 1-based start position on transcript
    read_end: int    # 1-based end position on transcript (inclusive)
    
    # Quality metrics
    mapq: float
    is_unique: bool
    mismatch_rate: float
    
    # Clipping info - detailed
    clip_5p_length: int  # 5' soft+hard clip
    clip_3p_length: int  # 3' soft+hard clip
    clip_length: int     # Total clip length
    clip_3p_frac: float  # 3' clip / read length
    clip_5p_frac: float  # 5' clip / read length
    clip_frac: float  # Total clip / read length
    
    # Alignment info
    aligned_frac: float
    has_large_internal_indel: bool
    num_internal_indel: int
    num_large_internal_indel: int
    large_internal_indel_frac: float


@dataclass
class JunctionBounds:
    """
    Splice junction boundaries for full-length read detection.
    
    Attributes:
        transcript_id: Transcript identifier
        left_genomic_pos: Left junction genomic position
        right_genomic_pos: Right junction genomic position
        left_transcript_pos: Left junction transcript position
        right_transcript_pos: Right junction transcript position
    """
    transcript_id: str
    left_genomic_pos: int
    right_genomic_pos: int
    left_transcript_pos: int
    right_transcript_pos: int


@dataclass
class StreamingTranscriptStats:
    """
    Streaming statistics collector for transcript analysis.
    
    Attributes:
        transcript_id: Transcript identifier
        length: Transcript length
        is_single_exon: Whether transcript is single-exon
        reads: List of supporting reads
        coverage: Coverage array (single-exon only)
        samples_with_support: Set of samples with reads
    """
    transcript_id: str
    length: int
    is_single_exon: bool
    reads: List[ReadInfo] = field(default_factory=list)
    coverage: Optional[np.ndarray] = field(default_factory=lambda: np.array([]))
    samples_with_support: Set[str] = field(default_factory=set)


# ============================================================================
# GTF Output Models
# ============================================================================

@dataclass
class GTFEntry:
    """
    Single GTF file entry.
    
    Attributes:
        chromosome: Chromosome/contig name
        source: Source/method name
        feature: Feature type (transcript, exon, etc.)
        start: Feature start (1-based)
        end: Feature end (1-based, inclusive)
        score: Quality score (or '.')
        strand: Strand ('+', '-', or '.')
        frame: Reading frame (0, 1, 2, or '.')
        attributes: Attribute string
    """
    chromosome: str
    source: str
    feature: str
    start: int
    end: int
    score: str
    strand: str
    frame: str
    attributes: str


# ============================================================================
# Confidence Assessment Models
# ============================================================================

@dataclass
class TranscriptConfidence:
    """
    PU learning confidence assessment results.
    
    Attributes:
        transcript_id: Transcript identifier
        confidence_score: Confidence score (0-1)
        model_used: Model used for scoring (always 'primary')
        transcript_type: Transcript type ('multi_exon' or 'single_exon')
        length: Transcript length
        total_reads: Total read count
        num_samples_with_reads: Number of samples with reads
        unique_map_ratio: Unique mapping ratio
        pass_confidence_filter: Whether passed confidence filter
        pass_expression_filter: Whether passed expression filter
        pass_truncation_filter: Whether passed truncation filter
    """
    transcript_id: str
    confidence_score: float
    model_used: str
    transcript_type: str
    length: int
    total_reads: int
    num_samples_with_reads: int
    unique_map_ratio: float
    pass_confidence_filter: bool = True
    pass_expression_filter: bool = True
    pass_truncation_filter: bool = True


@dataclass
class LocusMetrics:
    """
    Locus-level expression metrics.
    
    Attributes:
        total_expression: Total expression across locus
        dominant_transcript: Highest-expressed transcript ID
        dominant_expression: Expression of dominant transcript
        transcript_expressions: Expression per transcript
        locus_sample_count: Number of samples in locus
        transcripts: Set of transcript IDs in locus
    """
    total_expression: int
    dominant_transcript: str
    dominant_expression: int
    transcript_expressions: Dict[str, int]
    locus_sample_count: int
    transcripts: Set[str]


@dataclass
class FragmentRelationship:
    """
    Parent-fragment relationship information.
    
    Attributes:
        parent_id: Parent transcript identifier
        fragment_id: Fragment transcript identifier
        junction_start_index: Junction start index
        junction_end_index: Junction end index
        junction_match_ratio: Junction matching ratio
        truncation_confidence: Truncation confidence (1-3)
    """
    parent_id: str
    fragment_id: str
    junction_start_index: int
    junction_end_index: int
    junction_match_ratio: float
    truncation_confidence: int


@dataclass
class PromoterMotifs:
    """
    Core promoter motif detection results.
    
    Attributes:
        tata_box: TATA box detected
        caat_box: CAAT box detected
        gc_box: GC box detected
        initiator: Initiator element detected
        dpe: DPE element detected
        tfiib_bre: TFIIB recognition element detected
        motif_count: Total motif count
    """
    tata_box: bool = False
    caat_box: bool = False
    gc_box: bool = False
    initiator: bool = False
    dpe: bool = False
    tfiib_bre: bool = False
    motif_count: int = 0


# ============================================================================
# Alternative Polyadenylation Models
# ============================================================================

@dataclass
class ApaStats:
    """Alternative termination sites"""
    has_apa: bool  # True if multiple connected sites
    apa_sites: List[Tuple[int, int]] = field(default_factory=list) # List of (1-based transcriptomic position, read_count) tuples
    dominant_termination: int = 0  # 1-based transcriptomic position