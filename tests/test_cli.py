"""Command-line input checks and failure reporting for `lamp` and `lamp-train`."""

import gzip
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from lamp.common import cli_checks

REPO = Path(__file__).resolve().parents[1]
READ = "@r1\nACGTACGTAC\n+\nIIIIIIIIII\n"


def _inputs(tmp_path):
    (tmp_path / "a.gtf").write_text('chr1\tT\texon\t1\t9\t.\t+\t.\ttranscript_id "a";\n')
    (tmp_path / "a.fq").write_text(READ)
    (tmp_path / "g.fa").write_text(">chr1\nACGTACGTACGT\n")
    return {"--gtf-files": tmp_path / "a.gtf", "--fastq-files": tmp_path / "a.fq", "--genome": tmp_path / "g.fa",
            "--output": tmp_path / "out" / "merged.gtf"}


def _lamp(tmp_path, options, *extra, module="lamp"):
    args = [str(item) for pair in options.items() for item in pair]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))}
    return subprocess.run([sys.executable, "-m", module, *args, *extra], capture_output=True, text=True,
                          cwd=tmp_path, env=env, timeout=300)


def test_reads_must_be_fastq_or_fasta(tmp_path):
    with gzip.open(tmp_path / "unaligned.bam", "wb") as handle:  # BAM is BGZF: gzip magic, then "BAM\1"
        handle.write(b"BAM\x01" + b"\0" * 20)
    (tmp_path / "notes.txt").write_text("hello\n")
    (tmp_path / "empty.fq").write_text("")
    (tmp_path / "reads.fq.gz").write_bytes(gzip.compress(READ.encode()))

    assert "samtools fastq" in cli_checks.reads_problem(tmp_path / "unaligned.bam")
    assert "FASTQ or FASTA" in cli_checks.reads_problem(tmp_path / "notes.txt")
    assert "empty" in cli_checks.reads_problem(tmp_path / "empty.fq")
    assert "not a file" in cli_checks.reads_problem(tmp_path)
    assert cli_checks.reads_problem(tmp_path / "reads.fq.gz") is None


def test_genome_must_be_fasta(tmp_path):
    (tmp_path / "g.fa.gz").write_bytes(gzip.compress(b">chr1\nACGT\n"))
    (tmp_path / "g.gtf").write_text('chr1\tT\texon\t1\t9\t.\t+\t.\ttranscript_id "a";\n')

    assert cli_checks.genome_problem(tmp_path / "g.fa.gz") is None
    assert "FASTA" in cli_checks.genome_problem(tmp_path / "g.gtf")


@pytest.mark.parametrize("label, ok", [("LAMP", True), ("my_run-2", True), ("my run", False), ("my.run", False),
                                       ('a"b', False), ("", False)])
def test_label_characters(label, ok):
    assert (cli_checks.label_problem(label) is None) == ok


def test_output_must_be_a_writable_file_path(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        assert "cannot write" in cli_checks.output_problem(locked / "new" / "merged.gtf")
    finally:
        locked.chmod(0o755)
    assert "directory" in cli_checks.output_problem(tmp_path)
    assert cli_checks.output_problem(tmp_path / "new" / "merged.gtf") is None


def test_available_cpus_respects_the_cpu_affinity():
    expected = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    assert cli_checks.available_cpus() == expected


@pytest.mark.parametrize("extra, message", [
    (("--label", "my.run"), "--label"),
    (("--min-expr-frac", "1.5"), "--min-expr-frac"),
    (("--min-sample-diversity", "-1"), "--min-sample-diversity"),
    (("--trunc-expr-frac", "-0.1"), "--trunc-expr-frac"),
])
def test_lamp_rejects_bad_options_before_running(tmp_path, extra, message):
    result = _lamp(tmp_path, _inputs(tmp_path), *extra)

    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


def test_lamp_rejects_a_model_that_is_not_a_bundle_before_running(tmp_path):
    with zipfile.ZipFile(tmp_path / "other.zip", "w") as archive:
        archive.writestr("readme.txt", "not a model")

    result = _lamp(tmp_path, _inputs(tmp_path), "--model", tmp_path / "other.zip")

    assert result.returncode == 2 and "not a LAMP model bundle" in result.stderr, result.stderr


@pytest.mark.skipif(shutil.which("minimap2") is None, reason="minimap2 is not on PATH")
def test_failures_keep_the_traceback_in_the_log_only(tmp_path):
    options = _inputs(tmp_path)
    (tmp_path / "a.gtf").write_text('chrX\tT\texon\t1\t9\t.\t+\t.\ttranscript_id "a";\n'
                                    'chrX\tT\texon\t20\t29\t.\t+\t.\ttranscript_id "a";\n')  # chrX not in genome

    result = _lamp(tmp_path, options)

    assert result.returncode == 1
    assert "Pipeline execution failed" in result.stderr and "Traceback" not in result.stderr
    log = (tmp_path / "out" / "merged.log").read_text()
    assert "Traceback" in log and "lamp 1." in log.splitlines()[0]


def _training_options(tmp_path):
    (tmp_path / "a.gtf").write_text("".join(f'chr1\tT\texon\t{s}\t{s + 8}\t.\t+\t.\ttranscript_id "{t}";\n'
                                            for t, s in (("m", 100), ("m", 200), ("s", 900))))
    (tmp_path / "pos.gtf").write_text((tmp_path / "a.gtf").read_text())
    (tmp_path / "a.fq").write_text(READ)
    (tmp_path / "g.fa").write_text(">chr1\n" + "ACGT" * 300 + "\n")
    return {"--gtf-files": tmp_path / "a.gtf", "--fastq-files": tmp_path / "a.fq", "--genome": tmp_path / "g.fa",
            "--output-dir": tmp_path / "out", "--positive-gtf": tmp_path / "pos.gtf"}


@pytest.mark.parametrize("extra, message", [
    (("--n-bags", "0"), "--n-bags"),
    (("--overlap-threshold", "2"), "--overlap-threshold"),
    (("--exclude-chromosomes", "1"), "--exclude-chromosomes"),
    (("--label", "my run"), "--label"),
])
def test_lamp_train_rejects_bad_options_before_running(tmp_path, extra, message):
    result = _lamp(tmp_path, _training_options(tmp_path), "--train-model", *extra, module="lamp.run_model_training")

    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


def test_reads_in_sam_format_are_recognised(tmp_path):
    (tmp_path / "aligned.sam").write_text("@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:chr1\tLN:100\n")

    assert "SAM" in cli_checks.reads_problem(tmp_path / "aligned.sam")


@pytest.mark.parametrize("name, message", [("merged.log", ".log"), ("merged.gtf.gz", "plain")])
def test_output_names_lamp_cannot_write(tmp_path, name, message):
    assert message in cli_checks.output_problem(tmp_path / name)


def test_existing_output_must_be_writable(tmp_path):
    output = tmp_path / "merged.gtf"
    output.write_text("old")
    output.chmod(0o444)

    assert "cannot write" in cli_checks.output_problem(output)


def test_a_directory_given_as_model_is_named_as_such(tmp_path):
    from lamp.common.model_io import load_model_bundle

    with pytest.raises(ValueError, match="directory"):
        load_model_bundle(tmp_path)


def test_lamp_train_points_to_gff3_for_a_gff3_positive_file(tmp_path):
    options = _training_options(tmp_path)
    (tmp_path / "pos.gtf").write_text("##gff-version 3\nchr1\tT\tmRNA\t100\t208\t.\t+\t.\tID=t1\n"
                                      "chr1\tT\texon\t100\t108\t.\t+\t.\tParent=t1\n"
                                      "chr1\tT\texon\t200\t208\t.\t+\t.\tParent=t1\n")

    result = _lamp(tmp_path, options, "--train-model", module="lamp.run_model_training")

    assert result.returncode == 2 and "GFF3" in result.stderr, result.stderr


@pytest.mark.parametrize("extra, message", [
    (("--platform", "ont-cdna"), "--cdna-kit"),
    (("--cdna-kit", "PCS114"), "ont-cdna only"),
    (("--platform", "ont-cdna", "--cdna-kit", "PCS114", "--reads-oriented"), "exclude each other"),
])
def test_nanopore_cdna_read_options_are_checked(tmp_path, extra, message):
    result = _lamp(tmp_path, _inputs(tmp_path), *extra)

    assert result.returncode == 2 and message in result.stderr, result.stderr


def test_pychopper_needs_fastq_reads(tmp_path):
    options = _inputs(tmp_path)
    (tmp_path / "a.fq").write_text(">r1\nACGTACGTAC\n")  # FASTA: no base qualities for pychopper

    result = _lamp(tmp_path, options, "--platform", "ont-cdna", "--cdna-kit", "PCS114")

    assert result.returncode == 2 and "pychopper needs FASTQ reads" in result.stderr, result.stderr


def test_inputs_inside_the_intermediate_directory_are_rejected(tmp_path):
    options = _inputs(tmp_path)
    inside = tmp_path / "out" / "merged_intermediate" / "oriented_reads"
    inside.mkdir(parents=True)
    options["--fastq-files"] = inside / "S.lamp.fastq.gz"  # e.g. reads LAMP prepared in a previous run
    options["--fastq-files"].write_bytes(gzip.compress(READ.encode()))

    result = _lamp(tmp_path, options)

    assert result.returncode == 2 and "merged_intermediate" in result.stderr, result.stderr
    assert options["--fastq-files"].exists()


def test_sample_ids_may_not_contain_a_slash(tmp_path):
    result = _lamp(tmp_path, _inputs(tmp_path), "--sample-ids", "batch1/S1")

    assert result.returncode == 2 and "'/'" in result.stderr, result.stderr
