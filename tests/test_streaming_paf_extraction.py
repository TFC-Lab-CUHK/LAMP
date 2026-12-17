import numpy as np

from lamp.common.types import JunctionBounds, StreamingTranscriptStats
from lamp.feature_extraction.extraction import (
    extract_read_features_from_paf,
    process_paf_records,
    process_paf_records_parallel,
)


def test_extract_read_features_from_paf_fills_all_readinfo_fields():
    paf_line = (
        "read1\t105\t5\t95\t+\ttx1\t200\t9\t99\t90\t90\t60\t"
        "NM:i:7\tcg:Z:5S10M3I10M60D7M10S\tcs:Z::10*ac:10-aaaaaaaaaaaa:7"
    )

    read_info = extract_read_features_from_paf(paf_line, "sample_a", boundary_junc=None)

    assert read_info.read_id == "read1"
    assert read_info.transcript_id == "tx1"
    assert read_info.sample_name == "sample_a"
    assert read_info.read_length == 105
    assert read_info.aligned_length == 90
    assert read_info.read_start == 10
    assert read_info.read_end == 99
    assert read_info.mapq == 60.0
    assert read_info.is_unique is True
    assert read_info.mismatch_rate == 7 / 90
    assert read_info.clip_5p_length == 5
    assert read_info.clip_3p_length == 10
    assert read_info.clip_length == 15
    assert read_info.clip_5p_frac == 5 / 105
    assert read_info.clip_3p_frac == 10 / 105
    assert read_info.clip_frac == 15 / 105
    assert read_info.aligned_frac == 90 / 105
    assert read_info.num_internal_indel == 2
    assert read_info.num_large_internal_indel == 1
    assert read_info.has_large_internal_indel is True
    assert read_info.large_internal_indel_frac == 0.5


def test_extract_read_features_from_paf_applies_boundary_filter():
    boundary_junc = JunctionBounds(
        transcript_id="tx1",
        left_genomic_pos=0,
        right_genomic_pos=0,
        left_transcript_pos=15,
        right_transcript_pos=90,
    )
    paf_line = "read1\t100\t0\t70\t+\ttx1\t200\t20\t90\t70\t70\t60\tNM:i:0\tcg:Z:70M"

    assert extract_read_features_from_paf(paf_line, "sample_a", boundary_junc) is None


def test_extract_read_features_from_paf_skips_non_primary_records():
    paf_line = "read1\t100\t0\t70\t+\ttx1\t200\t20\t90\t70\t70\t60\ttp:A:S\tNM:i:0\tcg:Z:70M"

    assert extract_read_features_from_paf(paf_line, "sample_a", boundary_junc=None) is None


def test_process_paf_records_updates_stats_and_coverage():
    stats = {
        "tx1": StreamingTranscriptStats(
            transcript_id="tx1",
            length=20,
            is_single_exon=True,
            coverage=np.zeros(20, dtype=np.uint32),
        )
    }
    paf_lines = [
        "read1\t10\t0\t8\t+\ttx1\t20\t0\t8\t8\t8\t30\tNM:i:0\tcg:Z:8M",
        "read2\t12\t2\t10\t+\ttx1\t20\t5\t13\t8\t8\t0\tNM:i:1\tcg:Z:2S8M2S",
    ]

    processed = process_paf_records(paf_lines, "sample_a", stats, {})

    assert processed == 2
    assert [read.read_id for read in stats["tx1"].reads] == ["read1", "read2"]
    assert stats["tx1"].samples_with_support == {"sample_a"}
    assert stats["tx1"].coverage.tolist() == [0, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]


def test_process_paf_records_skips_later_chimeric_segments_for_same_read():
    stats = {
        "tx1": StreamingTranscriptStats("tx1", length=100, is_single_exon=False),
        "tx2": StreamingTranscriptStats("tx2", length=100, is_single_exon=False),
    }
    paf_lines = [
        "read1\t100\t0\t80\t+\ttx1\t100\t1\t81\t80\t80\t60\tNM:i:0\tcg:Z:80M",
        "read1\t100\t20\t100\t+\ttx2\t100\t5\t85\t80\t80\t60\tNM:i:0\tcg:Z:80M",
    ]

    processed = process_paf_records(paf_lines, "sample_a", stats, {})

    assert processed == 1
    assert [read.read_id for read in stats["tx1"].reads] == ["read1"]
    assert stats["tx2"].reads == []


def test_process_paf_records_parallel_matches_sequential_results():
    paf_lines = [
        "read1\t10\t0\t8\t+\ttx1\t20\t0\t8\t8\t8\t30\tNM:i:0\tcg:Z:8M",
        "read2\t12\t2\t10\t+\ttx1\t20\t5\t13\t8\t8\t0\tNM:i:1\tcg:Z:2S8M2S",
        "read2\t12\t0\t8\t+\ttx2\t20\t1\t9\t8\t8\t60\tNM:i:0\tcg:Z:8M",
        "read3\t10\t0\t8\t+\ttx2\t20\t2\t10\t8\t8\t60\tNM:i:0\tcg:Z:8M",
    ]
    sequential_stats = {
        "tx1": StreamingTranscriptStats("tx1", length=20, is_single_exon=True, coverage=np.zeros(20, dtype=np.uint32)),
        "tx2": StreamingTranscriptStats("tx2", length=20, is_single_exon=False),
    }
    parallel_stats = {
        "tx1": StreamingTranscriptStats("tx1", length=20, is_single_exon=True, coverage=np.zeros(20, dtype=np.uint32)),
        "tx2": StreamingTranscriptStats("tx2", length=20, is_single_exon=False),
    }

    sequential_processed = process_paf_records(paf_lines, "sample_a", sequential_stats, {})
    parallel_processed = process_paf_records_parallel(
        paf_lines, "sample_a", parallel_stats, {}, max_workers=2, batch_size=1
    )

    assert parallel_processed == sequential_processed
    assert {
        tid: [read.read_id for read in stats.reads]
        for tid, stats in parallel_stats.items()
    } == {
        tid: [read.read_id for read in stats.reads]
        for tid, stats in sequential_stats.items()
    }
    assert parallel_stats["tx1"].coverage.tolist() == sequential_stats["tx1"].coverage.tolist()


def _random_paf(seed=0, n_transcripts=50, n_reads=400):
    import random

    rng = random.Random(seed)
    lengths = {f"tx{i}": rng.randint(200, 900) for i in range(n_transcripts)}
    single = {tid for i, tid in enumerate(lengths) if i % 3 == 0}
    lines = []
    for r in range(n_reads):
        tid = rng.choice(list(lengths)[: n_transcripts - 10])  # the last 10 transcripts get no read
        tlen = lengths[tid]
        tstart = rng.randint(0, tlen // 3)
        tend = rng.randint(tstart + 50, tlen)
        qlen = tend - tstart + rng.randint(0, 40)
        clip = qlen - (tend - tstart)
        lines.append(f"read{r}\t{qlen}\t{clip}\t{qlen}\t+\t{tid}\t{tlen}\t{tstart}\t{tend}\t{tend - tstart}\t"
                     f"{tend - tstart}\t{rng.choice([0, 30, 60])}\tNM:i:{rng.randint(0, 9)}\ttp:A:P\t"
                     f"cg:Z:{clip}S{tend - tstart}M" if clip else
                     f"read{r}\t{qlen}\t0\t{qlen}\t+\t{tid}\t{tlen}\t{tstart}\t{tend}\t{tend - tstart}\t"
                     f"{tend - tstart}\t60\tNM:i:1\ttp:A:P\tcg:Z:{tend - tstart}M")
    junctions = {tid: JunctionBounds(transcript_id=tid, left_genomic_pos=1000, right_genomic_pos=5000,
                                     left_transcript_pos=40, right_transcript_pos=lengths[tid] - 60)
                 for tid in lengths if tid not in single}
    return lines, lengths, single, junctions


def _fresh_stats(lengths, single):
    return {tid: StreamingTranscriptStats(tid, length=n, is_single_exon=tid in single,
                                          coverage=np.zeros(n, dtype=np.uint32) if tid in single else np.array([]))
            for tid, n in lengths.items()}


def test_parallel_parsing_equals_sequential_on_many_batches():
    lines, lengths, single, junctions = _random_paf()
    sequential, parallel = _fresh_stats(lengths, single), _fresh_stats(lengths, single)

    n_sequential = process_paf_records(lines, "s", sequential, junctions)
    n_parallel = process_paf_records_parallel(lines, "s", parallel, junctions, max_workers=3, batch_size=17)

    assert n_parallel == n_sequential > 100
    for tid in lengths:
        assert [repr(read) for read in parallel[tid].reads] == [repr(read) for read in sequential[tid].reads], tid
        assert parallel[tid].samples_with_support == sequential[tid].samples_with_support
        assert np.array_equal(parallel[tid].coverage, sequential[tid].coverage)


def test_parser_batches_carry_only_reads_and_return_only_the_transcripts_they_touch():
    from lamp.feature_extraction import extraction

    lines, lengths, single, junctions = _random_paf(n_reads=20)
    layout = {tid: {"length": n, "is_single_exon": tid in single} for tid, n in lengths.items()}
    extraction._init_parser_worker(layout, junctions)  # done once per worker process

    batch_stats, processed = extraction._process_paf_record_batch((lines, "s"))

    sequential = _fresh_stats(lengths, single)
    expected = process_paf_records(lines, "s", sequential, junctions)
    assert set(batch_stats) == {tid for tid, stats in sequential.items() if stats.reads} and processed == expected
