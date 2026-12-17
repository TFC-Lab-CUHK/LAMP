"""
Core analysis modules for the LAMP pipeline: transcript scoring, filtering and end-site refinement.

Classes
-------
PUModelPredictor
    Applies a model of a LAMP model bundle to transcript features.
TranscriptPrioritizer
    Scores multi-exon and single-exon transcripts with the model bundle.
PostFilter
    Expression, structural and truncation filters applied after scoring.
ParallelTESAnalyzer
    Parallel analyzer for transcript end sites (TES).
TerminationSiteAnalyzer
    Detects alternative polyadenylation sites from read end positions.

Model training lives in ``lamp.training``.
"""

# APA (Alternative Polyadenylation) analysis
from .apa_finder import (
    ApaStats,
    ParallelTESAnalyzer,
    TerminationSiteAnalyzer,
)

# Post-filtering
from .post_filtering import PostFilter

# Prioritization
from .prioritizer import TranscriptPrioritizer

# PU prediction
from .pu_prediction import PUModelPredictor

__all__ = [
    # APA analysis
    "ApaStats",
    "ParallelTESAnalyzer",
    "TerminationSiteAnalyzer",
    # Post-filtering
    "PostFilter",
    # Prioritization
    "TranscriptPrioritizer",
    # PU prediction
    "PUModelPredictor",
]
