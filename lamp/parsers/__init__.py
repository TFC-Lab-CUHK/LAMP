"""
Parser modules for LAMP pipeline.

This module provides functionality for parsing GTF files, building
transcript structures, merging transcripts, and grouping them into loci.

Classes
-------
ExonInfo
    Data structure for exon information.
GTFEntry
    Represents a single GTF file entry.
GTFLineParser
    Parses individual lines from GTF files.
GTFWriter
    Writes transcript data to GTF format.
InputParser
    Parses input GTF files and builds transcript models.
MergedTranscriptInfo
    Information about merged transcripts.
TranscriptBuilder
    Builds transcript structures from parsed data.
TranscriptInfo
    Data structure for transcript information.
TranscriptLociGrouper
    Groups transcripts into genomic loci.
TranscriptMerger
    Merges overlapping transcripts.

Functions
---------
group_wrapper
    Convenience function for transcript grouping workflow.
"""

# Core data structures (defined in lamp.common.types)
from lamp.common.types import (
    ExonInfo,
    GTFEntry,
    MergedTranscriptInfo,
    TranscriptInfo,
)

# Transcript collapsing/merging
from .collapse import TranscriptMerger

# GTF parsing
from .gtf_line_parser import GTFLineParser

# GTF writing
from .gtf_writer import GTFWriter

# Input parsing
from .input_parser import InputParser

# Transcript building
from .transcript_builder import TranscriptBuilder

# Transcript grouping
from .transcript_grouping import (
    TranscriptLociGrouper,
    group_wrapper,
)

__all__ = [
    # Data structures
    "ExonInfo",
    "TranscriptInfo",
    # Collapsing/merging
    "MergedTranscriptInfo",
    "TranscriptMerger",
    # GTF parsing
    "GTFLineParser",
    # GTF writing
    "GTFEntry",
    "GTFWriter",
    # Input parsing
    "InputParser",
    # Transcript building
    "TranscriptBuilder",
    # Transcript grouping
    "TranscriptLociGrouper",
    "group_wrapper",
]
