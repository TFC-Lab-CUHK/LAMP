"""Checks of command-line inputs, run before any long step starts. Each returns a message, or None if all is well."""

import gzip
import os
import re
from pathlib import Path
from typing import Optional, Sequence, Union

PathLike = Union[str, Path]

_LABEL = re.compile(r"[A-Za-z0-9_-]+")


def available_cpus() -> int:
    """CPUs this process may use (respects cluster/container CPU affinity, unlike ``os.cpu_count()``)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS
        return os.cpu_count() or 1


def file_problem(path: PathLike, kind: str) -> Optional[str]:
    path = Path(path)
    if not path.exists():
        return f"{kind} file not found: {path}"
    if not path.is_file():
        return f"{kind} path is not a file: {path}"
    if path.stat().st_size == 0:
        return f"{kind} file is empty: {path}"
    return None


def _first_bytes(path: PathLike, size: int = 4) -> bytes:
    """First bytes of a file's content (decompressed if gzip/bgzip)."""
    with open(path, "rb") as handle:
        compressed = handle.read(2) == b"\x1f\x8b"
    try:
        with (gzip.open(path, "rb") if compressed else open(path, "rb")) as handle:
            return handle.read(size)
    except (OSError, EOFError):
        return b""


def reads_problem(path: PathLike) -> Optional[str]:
    problem = file_problem(path, "FASTQ")
    if problem:
        return problem
    head = _first_bytes(path)
    if head.startswith(b"BAM\x01"):
        return f"{path} is a BAM file; convert it to FASTQ first, e.g. `samtools fastq {path} > reads.fastq`"
    if head in (b"@HD\t", b"@SQ\t", b"@PG\t", b"@RG\t", b"@CO\t"):
        return f"{path} is a SAM file; convert it to FASTQ first, e.g. `samtools fastq {path} > reads.fastq`"
    if not head:
        return f"FASTQ file is empty or unreadable: {path}"
    if head[:1] not in (b"@", b">"):
        return f"{path} is not a FASTQ or FASTA file (records start with '@' or '>')"
    return None


def genome_problem(path: PathLike) -> Optional[str]:
    problem = file_problem(path, "genome FASTA")
    if problem:
        return problem
    if _first_bytes(path, 1) != b">":
        return f"{path} is not a FASTA file (it should start with '>'); plain or gzip-compressed FASTA is accepted"
    return None


def cdna_problem(platform: str, cdna_kit: Optional[str], reads_oriented: bool,
                 fastq_files: Sequence[PathLike] = ()) -> Optional[str]:
    """--cdna-kit / --reads-oriented: Nanopore cDNA reads are oriented with pychopper unless already oriented."""
    if platform != "ont-cdna":
        if cdna_kit or reads_oriented:
            return "--cdna-kit and --reads-oriented apply to --platform ont-cdna only"
        return None
    if cdna_kit and reads_oriented:
        return "--cdna-kit and --reads-oriented exclude each other"
    import importlib.util
    if importlib.util.find_spec("edlib") is None:
        return "edlib is needed for Nanopore cDNA reads: pip install edlib"
    if reads_oriented:
        return None
    if cdna_kit is None:
        return ("--platform ont-cdna orients the reads with pychopper: give the cDNA kit with --cdna-kit (e.g. PCS114), "
                "or --reads-oriented if the reads are already oriented")
    fasta = [str(path) for path in fastq_files if Path(path).is_file() and _first_bytes(path, 1) == b">"]
    if fasta:
        return (f"pychopper needs FASTQ reads (it filters reads by base quality), but {fasta[0]} is FASTA; give FASTQ "
                "files, or --reads-oriented if the reads are already oriented")
    from lamp.feature_extraction.cdna_reads import pychopper_python
    if pychopper_python() is None:
        return ("pychopper is needed to orient Nanopore cDNA reads, importable by Python: install it into the LAMP "
                "environment (conda install -c bioconda pychopper), or give oriented reads with --reads-oriented")
    return None


def label_problem(label: str) -> Optional[str]:
    if not _LABEL.fullmatch(label):
        return (f"--label {label!r} may only contain letters, digits, '_' and '-' (it prefixes the gene and "
                "transcript IDs, e.g. LAMP.1.1)")
    return None


def _writable_ancestor_problem(path: Path) -> Optional[str]:
    existing = path
    while not existing.exists():
        existing = existing.parent
    if not existing.is_dir():
        return f"cannot create {path}: {existing} is a file"
    if not os.access(existing, os.W_OK | os.X_OK):
        return f"cannot write to {existing}"
    return None


def output_problem(output: PathLike) -> Optional[str]:
    """--output must name a file in a directory that exists or can be created."""
    output = Path(output).absolute()
    if output.is_dir():
        return f"--output must be a file path, but {output} is a directory"
    if output.suffix == ".log":
        return f"--output must not end in .log: {output.stem}.log is the name of the run log"
    if output.suffix == ".gz":
        return "--output is written as a plain GTF file; give a name without .gz"
    if output.exists() and not os.access(output, os.W_OK):
        return f"cannot write to {output}"
    return _writable_ancestor_problem(output.parent)


def output_dir_problem(directory: PathLike) -> Optional[str]:
    directory = Path(directory).absolute()
    if directory.exists() and not directory.is_dir():
        return f"--output-dir {directory} is a file"
    return _writable_ancestor_problem(directory)
