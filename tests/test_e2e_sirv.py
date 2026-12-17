"""End-to-end regression test: run the CLI on the SIRV fixture and compare with the expected outputs.

A failure means the pipeline output changed. See tests/data/sirv_e2e/README.md for provenance.
"""

import gzip
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "data" / "sirv_e2e"
EXPECTED = FIXTURE / "expected"
GTF = "SIRV_isoforms_multi-fasta-annotation_C_170612a.gtf"
GENOME = "SIRV_isoforms_multi-fasta_170612a.fasta"
FASTQS = ("SRR6058583_first3000.fastq.gz", "SRR6058584_first3000.fastq.gz")

pytestmark = pytest.mark.skipif(shutil.which("minimap2") is None, reason="minimap2 is not on PATH")


def _copy_inputs(work: Path) -> Path:
    inputs = work / "inputs"
    inputs.mkdir()
    for name in (GTF, GENOME, *FASTQS):
        shutil.copy(FIXTURE / name, inputs / name)
    return inputs


def _run_lamp(work: Path, inputs: Path, *extra: str, gtf: str = GTF, genome: str = GENOME, output: str = "out"):
    cmd = [sys.executable, "-m", "lamp",
           "--gtf-files", str(inputs / gtf), str(inputs / gtf),
           "--fastq-files", *(str(inputs / f) for f in FASTQS),
           "--sample-ids", "SRR6058583", "SRR6058584",
           "--genome", str(inputs / genome),
           "--output", str(work / output / "merged.gtf"),
           "--threads", "2", *extra]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))}
    result = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    return result


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    work = tmp_path_factory.mktemp("sirv_e2e")
    _run_lamp(work, _copy_inputs(work), "--no-cleanup")
    return work


def _predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t").sort_values("transcript_id").reset_index(drop=True)


def test_final_gtf_matches_expected(run_dir):
    assert (run_dir / "out" / "merged.gtf").read_text() == (EXPECTED / "merged.gtf").read_text()


def test_predictions_match_expected(run_dir):
    got = _predictions(run_dir / "out" / "merged_intermediate" / "lamp_prediction.tsv")
    expected = _predictions(EXPECTED / "lamp_prediction.tsv")
    pd.testing.assert_frame_equal(got, expected, check_exact=False, rtol=1e-6)


def test_run_log_is_written_next_to_output(run_dir):
    log = run_dir / "out" / "merged.log"

    assert "LAMP PIPELINE COMPLETED" in log.read_text()
    assert not (run_dir / "merged.log").exists()


def test_prediction_rows_are_in_natural_transcript_order(run_dir):
    ids = pd.read_csv(run_dir / "out" / "merged_intermediate" / "lamp_prediction.tsv", sep="\t").transcript_id.tolist()

    def natural(text):
        return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]

    assert ids == sorted(ids, key=natural)


def test_resume_recomputes_when_inputs_changed_and_cleanup_keeps_user_files(run_dir, tmp_path):
    shutil.copytree(run_dir / "out", tmp_path / "out")
    inputs = _copy_inputs(tmp_path)
    sirv5 = [line for line in (inputs / GTF).read_text().splitlines(keepends=True) if line.startswith("SIRV5\t")]
    (inputs / "sirv5.gtf").write_text("".join(sirv5))
    (tmp_path / "out" / "merged_intermediate" / "notes.txt").write_text("mine")

    result = _run_lamp(tmp_path, inputs, "--resume", gtf="sirv5.gtf")

    chromosomes = {line.split("\t", 1)[0] for line in (tmp_path / "out" / "merged.gtf").read_text().splitlines()}
    assert chromosomes == {"SIRV5"}
    assert "differ from the previous run" in result.stdout + result.stderr
    assert [path.name for path in (tmp_path / "out" / "merged_intermediate").iterdir()] == ["notes.txt"]


def test_gzipped_genome_gives_the_same_result(tmp_path):
    inputs = _copy_inputs(tmp_path)
    with open(inputs / GENOME, "rb") as plain, gzip.open(inputs / f"{GENOME}.gz", "wb") as packed:
        shutil.copyfileobj(plain, packed)

    _run_lamp(tmp_path, inputs, genome=f"{GENOME}.gz")

    assert (tmp_path / "out" / "merged.gtf").read_text() == (EXPECTED / "merged.gtf").read_text()
    assert not (tmp_path / "out" / "merged_intermediate").exists()


def _pychopper_available():
    from lamp.feature_extraction.cdna_reads import pychopper_python
    return pychopper_python() is not None


@pytest.mark.skipif(not _pychopper_available(), reason="pychopper is not installed")
def test_nanopore_cdna_reads_are_oriented_before_mapping(tmp_path):
    from test_cdna_reads import SSP_CORE, SSP_REST, VNP_RC, _reverse_complement

    inputs = _copy_inputs(tmp_path)
    for name in FASTQS:  # the direct RNA reads as a cDNA library: primers added, half reverse complemented
        with gzip.open(inputs / name, "rt") as handle:
            lines = handle.read().splitlines()
        records = []
        for i in range(0, len(lines), 4):
            read = SSP_CORE + SSP_REST + lines[i + 1].replace("U", "T") + VNP_RC
            read = _reverse_complement(read) if (i // 4) % 2 else read
            records += [lines[i], read, "+", "I" * len(read)]
        with gzip.open(inputs / name, "wt") as handle:
            handle.write("\n".join(records) + "\n")

    result = _run_lamp(tmp_path, inputs, "--platform", "ont-cdna", "--cdna-kit", "PCS109")

    log = result.stdout + result.stderr
    assert "pychopper kept" in log and "reverse strand" not in log
    transcripts = [line for line in (tmp_path / "out" / "merged.gtf").read_text().splitlines() if "\ttranscript\t" in line]
    assert len(transcripts) > 20
    assert not (tmp_path / "out" / "merged_intermediate").exists()
