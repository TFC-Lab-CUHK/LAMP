"""Utility functions for the LAMP pipeline: file I/O, GTF formatting, logging and small numeric helpers."""

import gzip
import hashlib
import logging
import pickle
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Union

import numpy as np

from lamp.common.constants import LOG_FORMAT
from lamp.common.types import GTFEntry

logger = logging.getLogger(__name__)


def _file_md5(file_path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file MD5 without loading the whole file into memory."""
    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            md5.update(chunk)
    return md5.hexdigest()


# ============================================================================
# File I/O Utilities
# ============================================================================

def ensure_directory(directory: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if not.
    
    Args:
        directory: Path to directory
        
    Returns:
        Path object for directory
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_pickle(obj: Any, file_path: Union[str, Path], save_md5: bool = True):
    """
    Save object to a pickle file, optionally writing a hidden ``.<name>.md5`` checksum file.
    
    Args:
        obj: Object to save
        file_path: Output file path
        save_md5: Write the checksum file (default: True)
    """
    file_path = Path(file_path)
    ensure_directory(file_path.parent)

    # Serialize and save the object
    with open(file_path, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    if save_md5:
        md5_hash = _file_md5(file_path)

        # Save MD5 to hidden file
        md5_file = file_path.parent / f".{file_path.name}.md5"
        with open(md5_file, 'w') as f:
            f.write(md5_hash)
    
        logger.debug(f"Saved pickle: {file_path} (MD5: {md5_hash})")


def check_pickle_md5(file_path: Union[str, Path]) -> bool:
    """
    Check if pickle file's MD5 checksum matches stored hash.
    
    Args:
        file_path: Path to pickle file to check
        
    Returns:
        True only if the file and its MD5 file exist and match
    """
    file_path = Path(file_path)
    
    # Check if pickle file exists
    if not file_path.exists():
        return False
    
    # Check for MD5 file
    md5_file = file_path.parent / f".{file_path.name}.md5"
    if not md5_file.exists():
        # No MD5 file means we can't verify, return False (assume not valid)
        return False
    
    try:
        # Read stored MD5
        with open(md5_file, 'r') as f:
            stored_md5 = f.read().strip()
        
        # Calculate current MD5
        current_md5 = _file_md5(file_path)
        
        # Return match status
        return stored_md5 == current_md5
    except Exception as e:
        logger.warning(f"Error checking MD5 for {file_path}: {e}")
        return False


def open_text(file_path: Union[str, Path]) -> TextIO:
    """Open a text file for reading; ``.gz`` files are decompressed."""
    return gzip.open(file_path, "rt") if str(file_path).endswith(".gz") else open(file_path, "r")


_TRANSCRIPT_ID = re.compile(r'transcript_id\s+"?([^";]+)"?')


def count_gtf_transcripts(file_path: Union[str, Path]) -> Dict[str, int]:
    """Numbers of single-exon and multi-exon transcripts in a GTF, from its exon lines."""
    exons: Dict[str, int] = {}
    with open_text(file_path) as handle:
        for line in handle:
            fields = line.split("\t", 9)
            if len(fields) < 9 or fields[2] != "exon":
                continue
            match = _TRANSCRIPT_ID.search(fields[8])
            if match:
                exons[match.group(1)] = exons.get(match.group(1), 0) + 1
    single = sum(1 for n in exons.values() if n == 1)
    return {"single_exon": single, "multi_exon": len(exons) - single}


def gtf_chromosomes(file_path: Union[str, Path]) -> set:
    """Chromosome names used in a GTF file."""
    with open_text(file_path) as handle:
        return {line.split("\t", 1)[0] for line in handle if line.strip() and not line.startswith("#")}


def resolve_sample_ids(gtf_files: List[str], sample_ids: Optional[List[str]] = None) -> List[str]:
    """Sample IDs for the input GTFs (default: GTF file names without extension); they must be unique."""
    if sample_ids is None:
        ids = [Path(f).stem for f in gtf_files]
        duplicates = sorted({s for s in ids if ids.count(s) > 1})
        if duplicates:
            raise ValueError(f"GTF file names give duplicate sample IDs ({', '.join(duplicates)}); "
                             "name the samples with --sample-ids")
        return ids
    if len(sample_ids) != len(gtf_files):
        raise ValueError(f"{len(sample_ids)} sample IDs given for {len(gtf_files)} GTF files")
    unusable = [s for s in sample_ids if not s.strip() or "/" in s or s in (".", "..")]
    if unusable:
        raise ValueError(f"sample IDs may not be empty, '.' or '..', or contain '/' (got {unusable[0]!r})")
    duplicates = sorted({s for s in sample_ids if sample_ids.count(s) > 1})
    if duplicates:
        raise ValueError(f"sample IDs must be unique (duplicated: {', '.join(duplicates)})")
    return list(sample_ids)


def natural_sort_key(text: str) -> List[Union[int, str]]:
    """Sort key ordering embedded numbers numerically, e.g. LAMP.2.1 before LAMP.10.1."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


class _ConsoleFormatter(logging.Formatter):
    """Leaves tracebacks out of the console; the log file keeps them."""

    def format(self, record: logging.LogRecord) -> str:
        if record.exc_info or record.exc_text:
            record = logging.makeLogRecord({**record.__dict__, "exc_info": None, "exc_text": None})
        return super().format(record)


def configure_cli_logging(log_file: Optional[Union[str, Path]] = None, verbose: bool = False,
                          stream: TextIO = sys.stderr) -> None:
    """Configure root logging for a command-line entry point. Library code must never call this at import time.

    Tracebacks of logged exceptions go to the log file only, and to the console as well with ``verbose``.
    """
    console = logging.StreamHandler(stream)
    console.setFormatter(logging.Formatter(LOG_FORMAT) if verbose else _ConsoleFormatter(LOG_FORMAT))
    handlers: List[logging.Handler] = [console]
    if log_file is not None:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        handlers.append(file_handler)
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, handlers=handlers, force=True)


def load_pickle(file_path: Union[str, Path]) -> Any:
    """
    Load object from a pickle file (trusted local files only).
    
    Args:
        file_path: Input file path

    Returns:
        Loaded object
    """
    file_path = Path(file_path)
    
    # Load the pickle file
    with open(file_path, 'rb') as f:
        obj = pickle.load(f)
    
    logger.debug(f"Loaded pickle: {file_path}")
    return obj


# ============================================================================
# Statistical Utilities
# ============================================================================

def compute_distribution_stats(values: List[float]) -> Dict[str, float]:
    """
    Compute mean, standard deviation, and percentiles for a distribution.
    
    Args:
        values: List of numeric values
        
    Returns:
        Dictionary with keys: mean, sd, q10, q50, q90
    """
    if len(values) == 0:
        return {
            'mean': 0.0,
            'sd': 0.0,
            'q10': 0.0,
            'q50': 0.0,
            'q90': 0.0
        }
    
    arr = np.asarray(values, dtype=float)
    q10, q50, q90 = np.percentile(arr, [10, 50, 90])
    
    return {
        'mean': float(np.mean(arr)),
        'sd': float(np.std(arr)),
        'q10': float(q10),
        'q50': float(q50),
        'q90': float(q90)
    }


# ============================================================================
# Data Structure Utilities
# ============================================================================

def dataclass_dict_to_dataframe(dataclass_dict: Dict[str, Any]):
    """
    Convert a dictionary of dataclass objects to a pandas DataFrame.
    
    Args:
        dataclass_dict: Dictionary mapping IDs to dataclass objects
        
    Returns:
        DataFrame with one row per dataclass object
    """
    from dataclasses import asdict, is_dataclass

    import pandas as pd
    
    if not dataclass_dict:
        return pd.DataFrame()
    
    records = []
    for obj in dataclass_dict.values():
        if is_dataclass(obj):
            records.append(asdict(obj))
        elif isinstance(obj, dict):
            records.append(obj)
        else:
            raise ValueError(f"Object must be a dataclass or dict, got {type(obj)}")
    
    return pd.DataFrame(records)


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Default value if denominator is zero
        
    Returns:
        Division result or default
    """
    if denominator == 0:
        return default
    return numerator / denominator


# ============================================================================
# GTF Format Utilities
# ============================================================================

def create_gtf_transcript_entry(transcript_id: str, transcript_info, source: str = "LAMP", 
                                extra_attributes: Optional[Dict[str, Any]] = None) -> GTFEntry:
    """Create GTF entry for transcript feature.
    
    Args:
        transcript_id: Transcript identifier
        transcript_info: Transcript information object with chromosome, start, end, strand
        source: Source field value (default: "LAMP")
        extra_attributes: Additional attributes to include (e.g., {"n_samples": 10})
        
    Returns:
        GTFEntry for transcript feature
    """
    # Derive gene_id from transcript_id by removing the last part after the final dot
    gene_id = transcript_id.rsplit('.', 1)[0] if '.' in transcript_id else transcript_id
    
    # Build attributes string
    attrs = f'gene_id "{gene_id}"; transcript_id "{transcript_id}"'
    if extra_attributes:
        for key, value in extra_attributes.items():
            attrs += f'; {key} "{value}"'
    attrs += ';'
    
    return GTFEntry(
        chromosome=transcript_info.chromosome,
        source=source,
        feature="transcript",
        start=transcript_info.start,
        end=transcript_info.end,
        score=".",
        strand=transcript_info.strand,
        frame=".",
        attributes=attrs
    )


def create_gtf_exon_entry(transcript_id: str, transcript_info, exon, exon_number: int,
                          source: str = "LAMP") -> GTFEntry:
    """Create GTF entry for exon feature.
    
    Args:
        transcript_id: Transcript identifier
        transcript_info: Transcript information object with chromosome, strand
        exon: Exon object with start and end coordinates
        exon_number: Exon number (1-based)
        source: Source field value (default: "LAMP")
        
    Returns:
        GTFEntry for exon feature
    """
    # Derive gene_id from transcript_id by removing the last part after the final dot
    gene_id = transcript_id.rsplit('.', 1)[0] if '.' in transcript_id else transcript_id
    
    return GTFEntry(
        chromosome=transcript_info.chromosome,
        source=source,
        feature="exon",
        start=exon.start,
        end=exon.end,
        score=".",
        strand=transcript_info.strand,
        frame=".",
        attributes=f'gene_id "{gene_id}"; transcript_id "{transcript_id}"; exon_number "{exon_number}";'
    )


def format_gtf_line(entry: GTFEntry) -> str:
    """Format GTFEntry as a standard GTF line.
    
    Args:
        entry: GTFEntry object
        
    Returns:
        Formatted GTF line string (with newline)
    """
    return (
        f"{entry.chromosome}\t{entry.source}\t{entry.feature}\t"
        f"{entry.start}\t{entry.end}\t{entry.score}\t"
        f"{entry.strand}\t{entry.frame}\t{entry.attributes}\n"
    )
