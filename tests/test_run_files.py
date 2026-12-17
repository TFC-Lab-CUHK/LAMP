"""Tests for run files: intermediate directory, cleanup, recorded inputs for --resume, compressed genomes."""

import gzip
import os

from lamp.common import run_files


def test_intermediate_directory_and_log_are_named_after_the_output(tmp_path):
    assert run_files.intermediate_dir_for(tmp_path / "res" / "merged.gtf") == tmp_path / "res" / "merged_intermediate"
    assert run_files.log_file_for(tmp_path / "res" / "merged.gtf") == tmp_path / "res" / "merged.log"
    assert run_files.log_file_for(tmp_path / "merged") == tmp_path / "merged.log"


def _lamp_files(directory):
    directory.mkdir(exist_ok=True)
    for name in ("transcripts.fasta", ".transcripts.fasta.md5", "reads_info.pkl", ".reads_info.pkl.md5",
                 "lamp_prediction.tsv", run_files.RUN_INPUTS):
        (directory / name).write_text("x")


def test_cleanup_removes_only_files_written_by_lamp(tmp_path):
    work = tmp_path / "merged_intermediate"
    _lamp_files(work)
    (work / "notes.txt").write_text("mine")

    run_files.remove_intermediate_files(work)

    assert [path.name for path in work.iterdir()] == ["notes.txt"]


def test_cleanup_removes_the_directory_once_empty(tmp_path):
    work = tmp_path / "merged_intermediate"
    _lamp_files(work)

    run_files.remove_intermediate_files(work)

    assert not work.exists()


def _inputs(tmp_path, **changes):
    for name in ("a.gtf", "a.fastq", "g.fa"):
        if not (tmp_path / name).exists():
            (tmp_path / name).write_text(name)
    settings = dict(gtf_files=[tmp_path / "a.gtf"], fastq_files=[tmp_path / "a.fastq"], genome=tmp_path / "g.fa",
                    sample_ids=["a"], label="LAMP", minimap2_preset="map-ont")
    settings.update(changes)
    return run_files.run_inputs(**settings)


def test_changed_inputs_compares_files_and_settings_with_the_previous_run(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    assert run_files.changed_inputs(work, _inputs(tmp_path)) is None  # no previous run

    run_files.record_inputs(work, _inputs(tmp_path))
    assert run_files.changed_inputs(work, _inputs(tmp_path)) == []

    assert run_files.changed_inputs(work, _inputs(tmp_path, label="X")) == ["label"]
    stat = (tmp_path / "a.fastq").stat()
    os.utime(tmp_path / "a.fastq", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))  # file replaced or edited
    assert run_files.changed_inputs(work, _inputs(tmp_path)) == ["fastq_files"]


def test_compressed_genome_is_decompressed_into_the_intermediate_directory(tmp_path):
    plain = tmp_path / "g.fa"
    plain.write_text(">c1\nACGT\n")
    with gzip.open(tmp_path / "g.fa.gz", "wt") as handle:
        handle.write(">c1\nACGT\n")
    work = tmp_path / "work"
    work.mkdir()

    assert run_files.prepare_genome(plain, work) == str(plain)
    decompressed = run_files.prepare_genome(tmp_path / "g.fa.gz", work)

    assert decompressed == str(work / "genome.fa")
    assert (work / "genome.fa").read_text() == ">c1\nACGT\n"
    assert sorted(path.name for path in work.iterdir()) == ["genome.fa"]


def test_cleanup_keeps_a_symlinked_intermediate_directory(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    work = tmp_path / "merged_intermediate"
    work.symlink_to(scratch)
    _lamp_files(work)

    run_files.remove_intermediate_files(work)

    assert work.is_symlink() and list(scratch.iterdir()) == []
