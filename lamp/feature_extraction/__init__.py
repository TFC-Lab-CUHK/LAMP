"""
Feature extraction for the LAMP pipeline.

Maps reads to the merged candidate transcripts, turns the streamed minimap2 output into per-transcript read
metrics, and computes the features scored by the model.

Classes
-------
MappingToTranscriptome
    Builds the candidate transcript FASTA and index, maps reads and streams PAF-derived read metrics.
Minimap2Mapper
    Wrapper for the minimap2 aligner.
TranscriptSequenceExtractor
    Extracts candidate transcript sequences from the genome.
MetFeatureProcessor, SetFeatureProcessor
    Read-support features for multi-exon and single-exon transcripts.
MultiExonTranscriptFeatures, SingleExonTranscriptFeatures
    Feature records produced by the processors.

Functions
---------
extract_boundary_junctions
    Splice-junction boundaries of the candidate transcripts.
cache_streamed_metrics
    Save streamed read metrics for ``--resume``.

Candidate-pool features (used by model v2) are in ``lamp.feature_extraction.pool_features``.
"""

from lamp.common.types import ExonInfo, MergedTranscriptInfo, ReadInfo

from .alignment import (
    MappingToTranscriptome,
    Minimap2Mapper,
    TranscriptSequenceExtractor,
)
from .extraction import cache_streamed_metrics, extract_boundary_junctions
from .met_processing import MetFeatureProcessor, MultiExonTranscriptFeatures
from .set_processing import SetFeatureProcessor, SingleExonTranscriptFeatures

__all__ = [
    # Data structures
    "ExonInfo",
    "MergedTranscriptInfo",
    "ReadInfo",
    # Read mapping
    "MappingToTranscriptome",
    "Minimap2Mapper",
    "TranscriptSequenceExtractor",
    "cache_streamed_metrics",
    "extract_boundary_junctions",
    # Features
    "MetFeatureProcessor",
    "MultiExonTranscriptFeatures",
    "SetFeatureProcessor",
    "SingleExonTranscriptFeatures",
]
