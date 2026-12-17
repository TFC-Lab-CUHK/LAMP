import hashlib

import numpy as np

from lamp.common.utils import (
    check_pickle_md5,
    compute_distribution_stats,
    natural_sort_key,
    save_pickle,
)


def test_compute_distribution_stats_handles_empty_values():
    assert compute_distribution_stats([]) == {
        "mean": 0.0,
        "sd": 0.0,
        "q10": 0.0,
        "q50": 0.0,
        "q90": 0.0,
    }


def test_compute_distribution_stats_matches_numpy_for_singleton_and_mixed_values():
    for values in ([7], [1, 2.5, 4, 8, 16]):
        stats = compute_distribution_stats(values)
        arr = np.asarray(values, dtype=float)
        q10, q50, q90 = np.percentile(arr, [10, 50, 90])

        assert stats["mean"] == float(np.mean(arr))
        assert stats["sd"] == float(np.std(arr))
        assert stats["q10"] == float(q10)
        assert stats["q50"] == float(q50)
        assert stats["q90"] == float(q90)


def test_save_pickle_writes_md5_and_check_accepts_valid_file(tmp_path):
    path = tmp_path / "cache.pkl"

    save_pickle({"value": [1, 2, 3]}, path)

    md5_path = tmp_path / ".cache.pkl.md5"
    assert md5_path.exists()
    assert md5_path.read_text() == hashlib.md5(path.read_bytes()).hexdigest()
    assert check_pickle_md5(path) is True


def test_check_pickle_md5_rejects_tampered_file(tmp_path):
    path = tmp_path / "cache.pkl"
    save_pickle({"value": "original"}, path)

    path.write_bytes(path.read_bytes() + b"tampered")

    assert check_pickle_md5(path) is False


def test_natural_sort_key_orders_numbers_numerically():
    ids = ["LAMP.10.1", "LAMP.2.10", "LAMP.2.2", "LAMP.1.1"]

    assert sorted(ids, key=natural_sort_key) == ["LAMP.1.1", "LAMP.2.2", "LAMP.2.10", "LAMP.10.1"]


def test_sample_ids_default_to_gtf_file_names():
    from lamp.common.utils import resolve_sample_ids

    assert resolve_sample_ids(["runs/s1.gtf", "runs/s2.gtf"]) == ["s1", "s2"]
    assert resolve_sample_ids(["a/x.gtf", "b/y.gtf"], ["A", "B"]) == ["A", "B"]


def test_duplicate_or_mismatched_sample_ids_are_rejected():
    import pytest

    from lamp.common.utils import resolve_sample_ids

    with pytest.raises(ValueError, match="--sample-ids"):
        resolve_sample_ids(["s1/transcripts.gtf", "s2/transcripts.gtf"])  # StringTie default output names
    with pytest.raises(ValueError, match="unique"):
        resolve_sample_ids(["a.gtf", "b.gtf"], ["s", "s"])
    with pytest.raises(ValueError, match="2 GTF"):
        resolve_sample_ids(["a.gtf", "b.gtf"], ["s1"])


def test_gtf_chromosomes_reads_plain_and_gzipped_files(tmp_path):
    import gzip

    from lamp.common.utils import gtf_chromosomes

    text = "#header\nchr1\tT\texon\t1\t9\t.\t+\t.\ttranscript_id \"a\";\nchrX\tT\texon\t1\t9\t.\t+\t.\ttranscript_id \"b\";\n"
    (tmp_path / "a.gtf").write_text(text)
    with gzip.open(tmp_path / "a.gtf.gz", "wt") as handle:
        handle.write(text)

    assert gtf_chromosomes(tmp_path / "a.gtf") == gtf_chromosomes(tmp_path / "a.gtf.gz") == {"chr1", "chrX"}


def test_transcripts_are_built_from_gzipped_gtf(tmp_path):
    import gzip

    from lamp.parsers.transcript_builder import TranscriptBuilder

    lines = ['chr1\tT\ttranscript\t100\t900\t.\t+\t.\tgene_id "g"; transcript_id "t1";\n',
             'chr1\tT\texon\t100\t300\t.\t+\t.\tgene_id "g"; transcript_id "t1";\n',
             'chr1\tT\texon\t600\t900\t.\t+\t.\tgene_id "g"; transcript_id "t1";\n']
    (tmp_path / "a.gtf").write_text("".join(lines))
    with gzip.open(tmp_path / "a.gtf.gz", "wt") as handle:
        handle.write("".join(lines))

    plain = TranscriptBuilder().build_transcripts_from_gtf(str(tmp_path / "a.gtf"), "s1")
    zipped = TranscriptBuilder().build_transcripts_from_gtf(str(tmp_path / "a.gtf.gz"), "s1")

    assert list(plain) == list(zipped) == ["t1"]
    assert [(e.start, e.end) for e in zipped["t1"].exons] == [(100, 300), (600, 900)]


def test_count_gtf_transcripts_counts_exon_lines_per_transcript(tmp_path):
    import gzip

    from lamp.common.utils import count_gtf_transcripts

    rows = [("transcript", 1, 500, '"m"'), ("exon", 1, 100, '"m"'), ("exon", 400, 500, '"m"'),
            ("exon", 900, 1000, '"s"'), ("exon", 2000, 2100, "u")]  # unquoted IDs occur in some tools' output
    text = "#comment\n" + "".join(f"c1\tT\t{f}\t{a}\t{b}\t.\t+\t.\ttranscript_id {t};\n" for f, a, b, t in rows)
    with gzip.open(tmp_path / "x.gtf.gz", "wt") as handle:
        handle.write(text)

    assert count_gtf_transcripts(tmp_path / "x.gtf.gz") == {"single_exon": 2, "multi_exon": 1}
