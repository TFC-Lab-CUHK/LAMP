"""
LAMP - Long-read Transcriptome Assembly Merge Platform.

Merges long-read transcriptome assemblies from multiple samples into one high-confidence annotation.

Subpackages
-----------
parsers
    GTF parsing, transcript merging and locus grouping.
feature_extraction
    Read mapping and feature extraction.
core
    Transcript scoring, post-filtering and 3' end refinement.
training
    Model training.
common
    Shared data types, constants, utilities and model bundle I/O.

Example
-------
>>> from lamp import LAMPPipeline
>>> pipeline = LAMPPipeline(
...     gtf_files=['sample1.gtf', 'sample2.gtf'],
...     fastq_files=['sample1.fastq', 'sample2.fastq'],
...     genome_fasta='genome.fa',
...     output='results/merged.gtf'
... )
>>> pipeline.run_complete_pipeline()
"""

__version__ = "1.1.0"
__author__ = "Jizhou ZHANG"
__email__ = "jizhouzhang@cuhk.edu.hk"

# Subpackages
from . import common, core, feature_extraction, parsers


def __getattr__(name):
    # imported on first use, so that `python -m lamp.run_lamp` does not import the module twice
    if name == "LAMPPipeline":
        from .run_lamp import LAMPPipeline
        return LAMPPipeline
    raise AttributeError(f"module 'lamp' has no attribute {name!r}")


__all__ = [
    # Metadata
    "__version__",
    "__author__",
    "__email__",
    # Core modules
    "core",
    "feature_extraction",
    "parsers",
    # Common modules
    "common",
    # Main classes
    "LAMPPipeline",
]
