"""Files of a LAMP run: intermediate directory, run log, recorded inputs for --resume, decompressed genome."""

import gzip
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

RUN_INPUTS = "run_inputs.json"
DECOMPRESSED_GENOME = "genome.fa"
ORIENTED_READS_DIR = "oriented_reads"  # Nanopore cDNA reads prepared for mapping, one gzip FASTQ per sample
_ORIENTED_READS_SUFFIXES = (".lamp.fastq.gz", ".lamp.fastq.gz.partial", ".lamp.full.fastq", ".lamp.rescued.fastq",
                            ".lamp.pychopper_stats.tsv", ".lamp.pychopper.log", ".lamp.input.fastq",
                            ".lamp.input.fastq.gz")
# Every file LAMP writes to the intermediate directory; cleanup removes these and nothing else.
_CACHED_PICKLES = ("transcript_info.pkl", "reads_info.pkl", "boundary_junction.pkl", "met_feature.pkl",
                   "set_feature.pkl", "pool_features.pkl")
INTERMEDIATE_FILES = (
    RUN_INPUTS, DECOMPRESSED_GENOME, f"{DECOMPRESSED_GENOME}.partial",
    "collapsed_transcripts.gtf", "transcripts.fasta", ".transcripts.fasta.md5", "transcripts.fasta.mmi",
    "transcripts.fasta.mmi.partial", "lamp_prediction.tsv",
    *_CACHED_PICKLES, *(f".{name}.md5" for name in _CACHED_PICKLES),
)


def intermediate_dir_for(output: PathLike) -> Path:
    """``results/merged.gtf`` -> ``results/merged_intermediate``."""
    output = Path(output)
    return output.parent / f"{output.stem}_intermediate"


def log_file_for(output: PathLike) -> Path:
    """``results/merged.gtf`` -> ``results/merged.log``."""
    output = Path(output)
    return output.parent / f"{output.stem}.log"


def remove_intermediate_files(directory: PathLike) -> None:
    """Delete the files LAMP wrote to ``directory``; the directory itself only if nothing else is left in it."""
    directory = Path(directory)
    if not directory.is_dir():
        return
    for name in INTERMEDIATE_FILES:
        (directory / name).unlink(missing_ok=True)
    remove_prepared_reads(directory)
    if directory.is_symlink():
        return  # the user's link (e.g. to scratch space) stays
    if any(directory.iterdir()):
        logger.info(f"Kept {directory}: it holds files not written by LAMP")
    else:
        directory.rmdir()


def remove_prepared_reads(directory: PathLike) -> None:
    """Delete the Nanopore cDNA reads LAMP prepared in ``directory`` (they can be as large as the input reads)."""
    reads_dir = Path(directory) / ORIENTED_READS_DIR
    if reads_dir.is_dir() and not reads_dir.is_symlink():
        for path in reads_dir.iterdir():
            if path.name.endswith(_ORIENTED_READS_SUFFIXES):
                path.unlink()
        if not any(reads_dir.iterdir()):
            reads_dir.rmdir()


def _file_identity(path: PathLike) -> List[Any]:
    stat = Path(path).stat()
    return [str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns]


def run_inputs(gtf_files: Sequence[PathLike], fastq_files: Sequence[PathLike], genome: PathLike,
               sample_ids: Sequence[str], label: str, minimap2_preset: str,
               read_preparation: str = "") -> Dict[str, Any]:
    """Inputs and settings that cached intermediate results depend on."""
    from lamp import __version__
    return {"lamp": __version__, "gtf_files": [_file_identity(p) for p in gtf_files],
            "fastq_files": [_file_identity(p) for p in fastq_files], "genome": _file_identity(genome),
            "sample_ids": list(sample_ids), "label": label, "minimap2_preset": minimap2_preset,
            "read_preparation": read_preparation}


def record_inputs(directory: PathLike, inputs: Dict[str, Any]) -> None:
    (Path(directory) / RUN_INPUTS).write_text(json.dumps(inputs, indent=1))


def changed_inputs(directory: PathLike, inputs: Dict[str, Any]) -> Optional[List[str]]:
    """Names of the inputs that differ from the recorded run (None if no run was recorded)."""
    path = Path(directory) / RUN_INPUTS
    try:
        previous = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return [key for key in inputs if previous.get(key) != inputs[key]]


def is_gzipped(path: PathLike) -> bool:
    with open(path, "rb") as handle:
        return handle.read(2) == b"\x1f\x8b"


def prepare_genome(genome: PathLike, directory: PathLike, reuse: bool = False) -> str:
    """Path of an uncompressed genome FASTA: gzip/bgzip genomes are decompressed into ``directory`` once.

    With ``reuse``, a genome decompressed by a previous run with the same inputs is used again.
    """
    if not is_gzipped(genome):
        return str(genome)
    target = Path(directory) / DECOMPRESSED_GENOME
    if reuse and target.is_file():
        logger.info(f"Using the genome decompressed by the previous run: {target}")
        return str(target)
    partial = target.with_name(f"{DECOMPRESSED_GENOME}.partial")
    logger.info(f"Decompressing the genome to {target}")
    with gzip.open(genome, "rb") as source, open(partial, "wb") as destination:
        shutil.copyfileobj(source, destination, 16 * 1024 * 1024)
    os.replace(partial, target)
    return str(target)
