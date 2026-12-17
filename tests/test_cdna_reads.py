"""Nanopore cDNA read preparation: pychopper orientation and removal of the residual strand-switching primer."""

import gzip
import logging
import random

import pytest

from lamp.common import run_files
from lamp.feature_extraction.cdna_reads import (
    prepare_cdna_reads,
    pychopper_python,
    trim_ssp_tail,
)

needs_pychopper = pytest.mark.skipif(pychopper_python() is None, reason="pychopper is not installed")

SSP_CORE = "TTTCTGTTGGTGCTGATATTGCT"        # PCS109 strand-switching primer, as it starts the 5' end of a read
SSP_REST = "ACGATTCAGCTTGACCTTCGAATTTGGG"   # VVVVTT x4 + TTTGGG, left behind by pychopper
VNP_RC = "AAAAAAAAAGAAGATAGAGCGACAGGCAAGT"  # reverse complement of the PCS109 VNP primer (poly(A) end)
COMPLEMENT = str.maketrans("ACGT", "TGCA")
NO_TAIL = "TTTTC" * 20  # far from the primer rest (the rule tolerates 7 edits, so A/C/G-rich starts can match)


def _reverse_complement(sequence):
    return sequence.translate(COMPLEMENT)[::-1]


def _transcripts(n, seed=0):
    rng = random.Random(seed)
    return ["".join(rng.choice("ACGT") for _ in range(rng.randint(500, 800))) for _ in range(n)]


def _write_cdna_reads(path, transcripts):
    """Half of the reads as sequenced from the first strand (reverse complement), as in a cDNA library."""
    lines = []
    for i, transcript in enumerate(transcripts):
        read = SSP_CORE + SSP_REST + transcript + VNP_RC
        if i % 2:
            read = _reverse_complement(read)
        lines += [f"@read{i}", read, "+", "I" * len(read)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _read_sequences(path):
    with gzip.open(path, "rt") as handle:
        return handle.read().splitlines()[1::4]


def test_residual_strand_switching_primer_is_cut():
    read = "ACG" + SSP_REST + NO_TAIL

    sequence, quality, cut = trim_ssp_tail(read, "I" * len(read))

    assert cut and sequence == NO_TAIL and len(quality) == len(sequence)
    assert trim_ssp_tail(NO_TAIL, "I" * len(NO_TAIL)) == (NO_TAIL, "I" * len(NO_TAIL), False)


def test_reads_given_as_oriented_are_only_trimmed(tmp_path):
    reads = tmp_path / "oriented.fastq"
    tail = len(SSP_REST)
    reads.write_text(f"@a\n{SSP_REST}{NO_TAIL}\n+\n{'I' * (tail + 100)}\n@b\n{NO_TAIL}\n+\n{'I' * 100}\n")

    prepared = prepare_cdna_reads(reads, "S", tmp_path, kit=None, threads=1)

    assert _read_sequences(prepared) == [NO_TAIL, NO_TAIL]


@needs_pychopper
def test_pychopper_orients_reads_reproducibly(tmp_path):
    transcripts = _transcripts(200)
    reads = _write_cdna_reads(tmp_path / "reads.fastq", transcripts)

    first = _read_sequences(prepare_cdna_reads(reads, "S", tmp_path / "a", kit="PCS109", threads=2))
    second = _read_sequences(prepare_cdna_reads(reads, "S", tmp_path / "b", kit="PCS109", threads=2))

    assert first == second  # pychopper's cutoff tuning is seeded
    assert len(first) >= 0.9 * len(transcripts)
    forward = sum(any(t[:40] in read[:60] for t in transcripts) for read in first)
    assert forward == len(first)  # every kept read is in transcript orientation, primers and the SSP rest removed
    assert not list((tmp_path / "a" / run_files.ORIENTED_READS_DIR).glob("*.f*q")), "pychopper outputs left behind"


@needs_pychopper
def test_reads_without_the_kit_primers_are_summarised(tmp_path, caplog):
    transcripts = _transcripts(100)
    reads = tmp_path / "no_primers.fastq"  # e.g. direct RNA reads, or a kit with other primers
    reads.write_text("".join(f"@r{i}\n{t}\n+\n{'I' * len(t)}\n" for i, t in enumerate(transcripts)))

    with caplog.at_level(logging.INFO):
        prepare_cdna_reads(reads, "S", tmp_path, kit="PCS109", threads=2)

    assert "pychopper kept" in caplog.text  # the share kept is reported; it does not tell missing primers apart


def test_cleanup_removes_prepared_reads(tmp_path):
    work = tmp_path / "merged_intermediate"
    reads_dir = work / run_files.ORIENTED_READS_DIR
    reads_dir.mkdir(parents=True)
    for name in ("S.lamp.fastq.gz", "S.lamp.pychopper_stats.tsv", "S.lamp.pychopper.log"):
        (reads_dir / name).write_text("x")

    run_files.remove_intermediate_files(work)

    assert not work.exists()


def test_oriented_reads_may_be_multi_line_fasta(tmp_path):
    reads = tmp_path / "oriented.fa"
    long_read = SSP_REST + NO_TAIL + NO_TAIL
    reads.write_text(f">a desc\n{long_read[:60]}\n{long_read[60:]}\n>b\n{NO_TAIL}\n")

    prepared = prepare_cdna_reads(reads, "S", tmp_path, kit=None, threads=1)

    with gzip.open(prepared, "rt") as handle:
        assert handle.read() == f">a desc\n{NO_TAIL + NO_TAIL}\n>b\n{NO_TAIL}\n"


def test_reads_given_as_oriented_are_cut_only_where_the_primer_rest_starts_the_read():
    shifted = "T" * 12 + SSP_REST + NO_TAIL  # the pattern 12 nt into the read: not a primer rest left by pychopper

    assert trim_ssp_tail(shifted, "I" * len(shifted))[2]  # the rule used on pychopper output cuts it
    assert trim_ssp_tail(shifted, "I" * len(shifted), anchored=True) == (shifted, "I" * len(shifted), False)
    assert trim_ssp_tail("AC" + SSP_REST + NO_TAIL, "I" * 130, anchored=True)[0] == NO_TAIL
    assert trim_ssp_tail("", "", anchored=True) == ("", "", False) and trim_ssp_tail("", "") == ("", "", False)


def test_oriented_reads_may_be_wrapped_fastq_with_blank_lines(tmp_path):
    reads = tmp_path / "wrapped.fastq"
    reads.write_text(f"@a\n{NO_TAIL[:60]}\n{NO_TAIL[60:]}\n+\n{'@' * 60}\n{'+' * 40}\n@b\n{NO_TAIL}\n+b\n{'I' * 100}\n\n\n")

    prepared = prepare_cdna_reads(reads, "S", tmp_path, kit=None, threads=1)

    with gzip.open(prepared, "rt") as handle:
        assert handle.read() == f"@a\n{NO_TAIL}\n+\n{'@' * 60}{'+' * 40}\n@b\n{NO_TAIL}\n+\n{'I' * 100}\n"


@needs_pychopper
def test_pychopper_input_variants_give_the_same_reads(tmp_path):
    standard = _write_cdna_reads(tmp_path / "reads.fastq", _transcripts(200))
    lines = standard.read_text().splitlines()
    sra = tmp_path / "sra.fastq"  # fastq-dump style: the '+' line repeats the read name
    sra.write_text("\n".join(f"+{lines[i - 2][1:]}" if i % 4 == 2 else line for i, line in enumerate(lines)) + "\n")
    misnamed = tmp_path / "reads.bgz"  # gzip content without a .gz name
    misnamed.write_bytes(gzip.compress(standard.read_bytes()))

    expected = _read_sequences(prepare_cdna_reads(standard, "S", tmp_path / "a", kit="PCS109", threads=2))

    for i, variant in enumerate((sra, misnamed)):
        assert _read_sequences(prepare_cdna_reads(variant, "S", tmp_path / f"v{i}", kit="PCS109", threads=2)) == expected


@needs_pychopper
def test_reads_failing_pychopper_quality_filter_give_a_clear_error(tmp_path):
    reads = tmp_path / "low_quality.fastq"
    reads.write_text("".join(f"@r{i}\n{t}\n+\n{'!' * len(t)}\n" for i, t in enumerate(_transcripts(50))))

    with pytest.raises(RuntimeError, match="passed pychopper's filters"):
        prepare_cdna_reads(reads, "S", tmp_path, kit="PCS109", threads=2)


def test_cleanup_keeps_user_files_among_prepared_reads(tmp_path):
    work = tmp_path / "merged_intermediate"
    reads_dir = work / run_files.ORIENTED_READS_DIR
    reads_dir.mkdir(parents=True)
    (reads_dir / "my_backup.fastq.gz").write_text("mine")
    (reads_dir / "S.lamp.fastq.gz").write_text("x")

    run_files.remove_intermediate_files(work)

    assert [path.name for path in reads_dir.iterdir()] == ["my_backup.fastq.gz"]


def test_samples_are_prepared_concurrently_in_sample_order(tmp_path, monkeypatch):
    import threading

    from lamp.feature_extraction import cdna_reads

    both_running = threading.Barrier(2, timeout=10)  # breaks (and fails the test) if the samples run one by one
    calls = []

    def prepare(fastq, sample_id, directory, kit, threads, reuse=False):
        calls.append((sample_id, threads))
        both_running.wait()
        return f"{sample_id}.prepared"

    monkeypatch.setattr(cdna_reads, "prepare_cdna_reads", prepare)

    prepared = cdna_reads.prepare_cdna_samples(["a.fq", "b.fq"], ["A", "B"], tmp_path, "PCS109", threads=16)

    assert prepared == ["A.prepared", "B.prepared"]
    assert sorted(calls) == [("A", 8), ("B", 8)]
