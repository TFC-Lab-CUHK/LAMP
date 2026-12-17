"""Read mapping on the SIRV fixture (needs minimap2)."""

import logging
import random
import re
import shutil
import subprocess
import threading
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import pytest

from lamp.common.types import ExonInfo, MergedTranscriptInfo
from lamp.feature_extraction import alignment
from lamp.feature_extraction.alignment import (
    MappingToTranscriptome,
    TranscriptSequenceExtractor,
)

FIXTURE = Path(__file__).parent / "data" / "sirv_e2e"
GENOME = FIXTURE / "SIRV_isoforms_multi-fasta_170612a.fasta"
ANNOTATION = FIXTURE / "SIRV_isoforms_multi-fasta-annotation_C_170612a.gtf"
READS = ("SRR6058583_first3000.fastq.gz", "SRR6058584_first3000.fastq.gz")

needs_minimap2 = pytest.mark.skipif(shutil.which("minimap2") is None, reason="minimap2 is not on PATH")


def sirv_candidates(chromosome="SIRV1"):
    """Multi-exon SIRV transcripts on one chromosome, as merged candidates."""
    exons, strands = defaultdict(list), {}
    for line in ANNOTATION.read_text().splitlines():
        fields = line.split("\t")
        if len(fields) < 9 or fields[2] != "exon" or fields[0] != chromosome:
            continue
        tid = re.search(r'transcript_id "([^"]+)"', fields[8]).group(1)
        exons[tid].append((int(fields[3]), int(fields[4])))
        strands[tid] = fields[6]
    return {tid: MergedTranscriptInfo(transcript_id=tid, chromosome=chromosome, strand=strands[tid],
                                      start=min(s for s, _ in ex), end=max(e for _, e in ex),
                                      exons=[ExonInfo(s, e) for s, e in sorted(ex)], source_samples={"A"})
            for tid, ex in exons.items() if len(ex) > 1}


@needs_minimap2
def test_read_support_counts_samples_by_id_not_by_file_name(tmp_path):
    fastqs = []
    for replicate, reads in zip(("rep1", "rep2"), READS):
        (tmp_path / replicate).mkdir()
        fastqs.append(str(shutil.copy(FIXTURE / reads, tmp_path / replicate / "reads.fastq.gz")))
    mapping = MappingToTranscriptome(str(GENOME), intermediate_dir=str(tmp_path / "work"), total_threads=2)

    result = mapping.run(sirv_candidates(), {}, fastqs, sample_ids=["A", "B"])

    supported = [stats.samples_with_support for stats in result.reads_info.values()]
    assert set(result) == {"A", "B"}
    assert set().union(*supported) == {"A", "B"}
    assert max(len(samples) for samples in supported) == 2


def _random_reads(path, n=200, length=800):
    rng = random.Random(0)
    reads = ("".join(rng.choice("ACGT") for _ in range(length)) for _ in range(n))
    path.write_text("".join(f"@r{i}\n{seq}\n+\n{'I' * length}\n" for i, seq in enumerate(reads)))
    return str(path)


@needs_minimap2
def test_samples_without_alignments_are_reported(tmp_path, caplog):
    unrelated = _random_reads(tmp_path / "unrelated.fastq")
    mapping = MappingToTranscriptome(str(GENOME), intermediate_dir=str(tmp_path / "a"), total_threads=2)
    with caplog.at_level(logging.WARNING):
        mapping.run(sirv_candidates(), {}, [str(FIXTURE / READS[0]), unrelated], sample_ids=["A", "B"])
    assert "B: no reads aligned to the merged transcripts" in caplog.text

    mapping = MappingToTranscriptome(str(GENOME), intermediate_dir=str(tmp_path / "b"), total_threads=2)
    with pytest.raises(ValueError, match="No reads aligned"):
        mapping.run(sirv_candidates(), {}, [unrelated], sample_ids=["B"])


def _skip_minimap2_check(monkeypatch):
    monkeypatch.setattr(alignment.Minimap2Mapper, "_check_minimap2", lambda self: None)


def test_interrupt_cancels_queued_samples_and_stops_running_minimap2(tmp_path, monkeypatch):
    _skip_minimap2_check(monkeypatch)
    mapping = MappingToTranscriptome(str(GENOME), intermediate_dir=str(tmp_path), total_threads=1)
    started, running, released = [], threading.Event(), threading.Event()

    def mapping_job(index, fastq, stats, junctions, preset, sample_name):
        started.append(sample_name)
        running.set()
        released.wait(10)  # like minimap2: runs until terminated
        raise RuntimeError("terminated")

    def ctrl_c_while_waiting(futures):
        running.wait(10)
        raise KeyboardInterrupt

    monkeypatch.setattr(mapping.mapper, "map_reads_to_stats", mapping_job)
    monkeypatch.setattr(mapping.mapper, "terminate_running", released.set)
    monkeypatch.setattr(alignment, "as_completed", ctrl_c_while_waiting)
    with pytest.raises(KeyboardInterrupt):
        mapping._map_reads_batch_streaming(["a.fq", "b.fq", "c.fq"], ["A", "B", "C"], "index.mmi",
                                           sirv_candidates(), {}, {})

    assert started == ["A"] and released.is_set()


def test_no_minimap2_starts_once_mapping_is_being_stopped(monkeypatch):
    _skip_minimap2_check(monkeypatch)
    mapper = alignment.Minimap2Mapper(threads=1)
    monkeypatch.setattr(alignment.subprocess, "Popen", lambda *a, **k: pytest.fail("minimap2 was started"))

    mapper.terminate_running()
    with pytest.raises(RuntimeError, match="stopped"):
        mapper.map_reads_to_stats("index.mmi", "a.fq", {}, {}, "map-ont", "A")


def test_terminate_running_stops_minimap2_processes(monkeypatch):
    _skip_minimap2_check(monkeypatch)
    mapper = alignment.Minimap2Mapper(threads=1)
    process = subprocess.Popen(["sleep", "60"])
    mapper._running.add(process)

    mapper.terminate_running()

    assert process.wait(timeout=10) != 0


def test_minimap2_index_is_never_left_half_written(tmp_path, monkeypatch):
    _skip_minimap2_check(monkeypatch)

    def killed(cmd, **kwargs):
        Path(cmd[cmd.index("-d") + 1]).write_text("partial index")
        raise subprocess.CalledProcessError(1, cmd, stderr="killed")

    monkeypatch.setattr(alignment.subprocess, "run", killed)
    fasta = tmp_path / "transcripts.fasta"
    fasta.write_text(">t1\nACGT\n")

    with pytest.raises(RuntimeError):
        alignment.Minimap2Mapper(threads=1).create_index(str(fasta), "map-ont")

    assert [path.name for path in tmp_path.iterdir()] == ["transcripts.fasta"]


def test_candidates_the_genome_cannot_supply_are_summarised(caplog):
    extractor = TranscriptSequenceExtractor(str(GENOME))
    good = sirv_candidates()
    renamed = {f"x{tid}": replace(tx, chromosome="chrSIRV1") for tid, tx in good.items()}
    beyond = {"far": replace(next(iter(good.values())), exons=[ExonInfo(1, 100), ExonInfo(9_000_000, 9_000_100)])}

    with caplog.at_level(logging.WARNING):
        _, fasta = extractor.generate_fasta({**good, **renamed, **beyond}, {}, "unused.fasta")

    assert fasta.count(">") == len(good)
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1, warnings
    assert "chrSIRV1" in warnings[0] and "same chromosome names" in warnings[0] and "past the end" in warnings[0]
    with pytest.raises(ValueError, match="same chromosome names"):
        extractor.generate_fasta(renamed, {}, "unused.fasta")


@needs_minimap2
def test_reads_not_in_transcript_orientation_are_reported(tmp_path, caplog):
    import gzip

    complement = str.maketrans("ACGTUacgtu", "TGCAAtgcaa")
    with gzip.open(FIXTURE / READS[0], "rt") as source:
        lines = source.read().splitlines()[:4000]
    reversed_reads = []
    for i in range(0, len(lines), 4):  # unoriented cDNA: about half of the reads are reverse complements
        sequence = lines[i + 1].translate(complement)[::-1] if i % 8 == 0 else lines[i + 1]
        reversed_reads += [lines[i], sequence, "+", lines[i + 3]]
    (tmp_path / "unoriented.fastq").write_text("\n".join(reversed_reads) + "\n")
    mapping = MappingToTranscriptome(str(GENOME), intermediate_dir=str(tmp_path / "work"), total_threads=2)

    with caplog.at_level(logging.WARNING):
        mapping.run(sirv_candidates(), {}, [str(FIXTURE / READS[1]), str(tmp_path / "unoriented.fastq")],
                    sample_ids=["A", "B"])

    orientation = [r.getMessage() for r in caplog.records if "reverse strand" in r.getMessage()]
    assert len(orientation) == 1 and orientation[0].startswith("B:"), orientation


@needs_minimap2
def test_reads_that_hardly_align_are_reported_with_the_platform_hint(tmp_path, caplog):
    mapping = MappingToTranscriptome(str(GENOME), intermediate_dir=str(tmp_path), total_threads=2,
                                     minimap2_preset="map-hifi", orientation_hint="HINT")  # Nanopore reads, PacBio preset
    with caplog.at_level(logging.WARNING):
        mapping.run(sirv_candidates(), {}, [str(FIXTURE / READS[0])], sample_ids=["A"])

    assert "A: only" in caplog.text and "align to the merged transcripts" in caplog.text and "HINT" in caplog.text
