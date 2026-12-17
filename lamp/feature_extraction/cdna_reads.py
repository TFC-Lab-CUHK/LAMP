"""
Preparation of Oxford Nanopore cDNA reads, as for the reads the Nanopore cDNA model was trained on.

1. pychopper (``-m edlib``) finds the cDNA primers, orients the reads into transcript orientation and trims the
   primers; full-length and rescued reads are kept (see pychopper_run.py for how it is run).
2. The rest of the strand-switching primer that pychopper leaves on the 5' end (VVVVTT x4 followed by the
   template-switching TTTGGG) is cut off. On pychopper output the rule of the training reads is used: the pattern is
   searched in the first 70 nt. Reads oriented beforehand (``--reads-oriented``) may lack the primer rest, and in
   sequence without it that search finds a match in most reads, so there the match must start within the first 10 nt.
"""

import gzip
import importlib.util
import logging
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

from lamp.common.run_files import ORIENTED_READS_DIR

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

CDNA_KITS = ("PCS109", "PCS110", "PCS111", "PCS114", "LSK114", "PCB111", "PCB114")  # as accepted by pychopper -k
SSP_TAIL = "VVVVTTVVVVTTVVVVTTVVVVTTTGGG"
SSP_TAIL_EQUALITIES = [("V", "A"), ("V", "C"), ("V", "G")]
SSP_TAIL_WINDOW = 70     # searched within the first 70 nt of a read
SSP_TAIL_MAX_EDITS = 7
SSP_TAIL_MAX_START = 9   # reads oriented beforehand: the match must start within the first 10 nt
PYCHOPPER_RUNNER = Path(__file__).with_name("pychopper_run.py")
PREPARED_SUFFIX = ".lamp.fastq.gz"
MIN_THREADS_PER_SAMPLE = 4  # pychopper's main process is the bottleneck, so samples are prepared side by side


def orientation_hint(platform: str, reads_oriented: bool = False) -> str:
    """What to do when many reads align against the transcript strand, by platform."""
    if platform == "ont-cdna" and reads_oriented:
        return "they do not seem oriented: let LAMP orient them with --cdna-kit instead of --reads-oriented"
    if platform == "ont-cdna":
        return ("pychopper did not orient them: if the reads were already processed by pychopper, use "
                "--reads-oriented; otherwise check --cdna-kit")
    if platform == "pacbio":
        return "use Iso-Seq full-length (FLNC) reads, which are oriented"
    return "for Nanopore cDNA reads use --platform ont-cdna with --cdna-kit, which orients them"


def pychopper_python() -> Optional[str]:
    """Python interpreter that can import pychopper: LAMP's own, or the one of the ``pychopper`` on PATH."""
    if importlib.util.find_spec("pychopper") is not None:
        return sys.executable
    script = shutil.which("pychopper")
    if script is None:
        return None
    try:
        with open(script, errors="replace") as handle:
            head = [handle.readline() for _ in range(3)]
    except OSError:
        return None
    wrapped = re.search(r"exec' \"?([^\"\s]+)\"?\s", "".join(head))  # conda's wrapper for long interpreter paths
    shebang = head[0][2:].split() if head[0].startswith("#!") else []
    if wrapped:
        python = wrapped.group(1)
    elif shebang[:1] == ["/usr/bin/env"] and len(shebang) > 1:
        python = shutil.which(shebang[1])
    else:
        python = shebang[0] if shebang else None
    if python is None or subprocess.run([python, "-c", "import pychopper"], capture_output=True).returncode != 0:
        return None
    return python


def trim_ssp_tail(sequence: str, quality: str, anchored: bool = False) -> Tuple[str, str, bool]:
    """Cut the residual strand-switching primer off the 5' end of an oriented read (see the module docstring)."""
    import edlib

    if not sequence:
        return sequence, quality, False
    window = sequence[:SSP_TAIL_WINDOW]
    if not anchored:
        hit = edlib.align(SSP_TAIL, window, mode="HW", task="locations", k=SSP_TAIL_MAX_EDITS,
                          additionalEqualities=SSP_TAIL_EQUALITIES)
        if hit["editDistance"] == -1 or not hit["locations"]:
            return sequence, quality, False
        cut = hit["locations"][0][1] + 1
    else:
        hit = edlib.align(SSP_TAIL, window, mode="HW", task="path", k=SSP_TAIL_MAX_EDITS,
                          additionalEqualities=SSP_TAIL_EQUALITIES)
        ends = [end for start, end in (hit["locations"] if hit["editDistance"] != -1 else [])
                if (start if start is not None else end - len(SSP_TAIL) + 1) <= SSP_TAIL_MAX_START]
        if not ends:
            return sequence, quality, False
        cut = ends[0] + 1
    return sequence[cut:], quality[cut:], True


def _is_gzipped(path: PathLike) -> bool:
    with open(path, "rb") as handle:
        return handle.read(2) == b"\x1f\x8b"


def _read_records(path: PathLike) -> Iterator[Tuple[str, str, Optional[str]]]:
    """(header line, sequence, quality) of FASTQ records, or (header line, sequence, None) of FASTA records; wrapped
    sequence and quality lines are joined, blank lines skipped; plain or gzip-compressed."""
    with (gzip.open(path, "rt") if _is_gzipped(path) else open(path)) as handle:
        lines = (line.rstrip("\r\n") for line in handle)
        lines = (line for line in lines if line.strip())
        header = next(lines, None)
        while header is not None:
            if header.startswith(">"):
                sequence, following = [], None
                for line in lines:
                    if line.startswith(">"):
                        following = line
                        break
                    sequence.append(line.strip())
                yield header, "".join(sequence), None
                header = following
                continue
            sequence = []
            for line in lines:
                if line.startswith("+"):
                    break
                sequence.append(line.strip())
            sequence = "".join(sequence)
            quality = ""
            while len(quality) < len(sequence):  # quality lines may start with '@' or '+'
                line = next(lines, None)
                if line is None:
                    break
                quality += line.strip()
            yield header, sequence, quality
            header = next(lines, None)


def write_trimmed(sources: List[PathLike], destination: Path, anchored: bool = False) -> Dict[str, int]:
    """Concatenate reads into one gzip file (FASTQ or FASTA, as read), cutting residual strand-switching primers;
    written atomically."""
    partial = destination.with_name(f"{destination.name}.partial")
    reads = trimmed = 0
    with gzip.open(partial, "wt", compresslevel=1) as out:
        for source in sources:
            for header, sequence, quality in _read_records(source):
                sequence, trimmed_quality, cut = trim_ssp_tail(sequence, quality or "", anchored)
                reads += 1
                trimmed += cut
                if quality is None:
                    out.write(f"{header}\n{sequence}\n")
                else:
                    out.write(f"{header}\n{sequence}\n+\n{trimmed_quality}\n")
    os.replace(partial, destination)
    return {"reads": reads, "trimmed": trimmed}


def _pychopper_input(fastq: PathLike, out_dir: Path, sample_id: str) -> Path:
    """pychopper chooses its decompressor by the file name, so give it a name that matches the content."""
    compressed = _is_gzipped(fastq)
    if str(fastq).endswith(".gz") == compressed:
        return Path(fastq)
    link = out_dir / f"{sample_id}.lamp.input.fastq{'.gz' if compressed else ''}"
    link.unlink(missing_ok=True)
    link.symlink_to(Path(fastq).resolve())
    return link


def _report_pychopper(sample_id: str, stats_file: Path, kept: int) -> None:
    counts = {}
    for line in stats_file.read_text().splitlines()[1:]:
        category, name, value = (line.split("\t") + ["", "", ""])[:3]
        if category == "ReadStats":
            counts[name] = int(float(value))
    passed = counts.get("PassReads", 0)
    share = kept / passed if passed else 0.0
    logger.info(f"{sample_id}: pychopper kept {kept:,} oriented reads of {passed:,} passing its quality filter "
                f"({share:.0%}); {counts.get('QcFail', 0):,} reads below mean quality 7 and "
                f"{counts.get('LenFail', 0):,} fragments shorter than 50 nt removed")


def _run_pychopper(python: str, fastq: PathLike, out_dir: Path, sample_id: str, kit: str, threads: int,
                   cutoff: Optional[float]) -> Tuple[Path, Path, Path]:
    full, rescued = out_dir / f"{sample_id}.lamp.full.fastq", out_dir / f"{sample_id}.lamp.rescued.fastq"
    stats, log = out_dir / f"{sample_id}.lamp.pychopper_stats.tsv", out_dir / f"{sample_id}.lamp.pychopper.log"
    source = _pychopper_input(fastq, out_dir, sample_id)
    command = [python, str(PYCHOPPER_RUNNER), "-k", kit, "-m", "edlib", "-t", str(threads), "-S", str(stats),
               "-u", os.devnull, "-w", str(rescued), *(["-q", str(cutoff)] if cutoff is not None else []),
               str(source), str(full)]
    logger.info(f"{sample_id}: orienting reads with pychopper (kit {kit})")
    with open(log, "w") as handle:
        returncode = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT).returncode
    if source != Path(fastq):
        source.unlink()
    if returncode != 0:
        output = log.read_text(errors="replace").strip()
        if "ZeroDivisionError" in output:
            raise RuntimeError(f"no read of {sample_id} passed pychopper's filters (mean base quality >= 7, length "
                               ">= 50 nt)")
        last = output.splitlines()[-1] if output else "no output"
        raise RuntimeError(f"pychopper failed for {sample_id}: {last} (full output in {log})")
    log.unlink()
    return full, rescued, stats


def prepare_cdna_reads(fastq: PathLike, sample_id: str, directory: PathLike, kit: Optional[str], threads: int,
                       reuse: bool = False, cutoff: Optional[float] = None) -> str:
    """Oriented, trimmed reads of one Nanopore cDNA sample (gzip file in ``directory``/oriented_reads).

    With ``kit`` None the reads are taken as already oriented and only the residual primer is cut. ``cutoff`` fixes
    pychopper's cutoff instead of tuning it. With ``reuse``, a result of a previous run is used again.
    """
    out_dir = Path(directory) / ORIENTED_READS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{sample_id}{PREPARED_SUFFIX}"
    if reuse and final.is_file():
        logger.info(f"{sample_id}: using the reads prepared by the previous run")
        return str(final)
    if kit is None:
        counts = write_trimmed([fastq], final, anchored=True)
    else:
        python = pychopper_python()
        if python is None:
            raise RuntimeError("pychopper is needed to orient Nanopore cDNA reads (conda install -c bioconda pychopper)")
        full, rescued, stats = _run_pychopper(python, fastq, out_dir, sample_id, kit, threads, cutoff)
        counts = write_trimmed([full, rescued], final)
        _report_pychopper(sample_id, stats, counts["reads"])
        full.unlink()
        rescued.unlink()
    logger.info(f"{sample_id}: {counts['reads']:,} oriented reads, residual strand-switching primer cut from "
                f"{counts['trimmed']:,}")
    return str(final)


def prepare_cdna_samples(fastq_files: Sequence[PathLike], sample_ids: Sequence[str], directory: PathLike,
                         kit: Optional[str], threads: int, reuse: bool = False) -> List[str]:
    """prepare_cdna_reads for every sample, several samples at a time (one pychopper process keeps about one CPU busy,
    whatever its thread count); the result does not depend on the thread split."""
    workers = max(1, min(len(fastq_files), threads // MIN_THREADS_PER_SAMPLE))
    per_sample = max(1, threads // workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(prepare_cdna_reads, fastq, sample_id, directory, kit, per_sample, reuse=reuse)
                for fastq, sample_id in zip(fastq_files, sample_ids)]
        return [job.result() for job in jobs]
