import numpy as np
import pytest

from lamp.training import cutoffs


def _gtf(path, rows):
    lines = []
    for chrom, tid, n_exons in rows:
        for k in range(n_exons):
            start = 100 + 1000 * k
            lines.append(f'{chrom}\tT\texon\t{start}\t{start + 200}\t.\t+\t.\tgene_id "g"; transcript_id "{tid}";\n')
    path.write_text("".join(lines))
    return str(path)


def test_held_out_chromosome_has_most_positive_transcripts(tmp_path):
    gtf = _gtf(tmp_path / "pos.gtf", [("chr2", "a", 3), ("chr2", "b", 1), ("chr1", "c", 5), ("chr10", "d", 1),
                                      ("chr10", "e", 1)])

    assert cutoffs.held_out_chromosome(gtf) == "chr2"  # chr2 and chr10 tie on 2 transcripts; natural order first
    assert cutoffs.held_out_chromosome(gtf, exclude=["chr2"]) == "chr10"


def test_held_out_chromosome_is_none_without_transcripts(tmp_path):
    assert cutoffs.held_out_chromosome(_gtf(tmp_path / "pos.gtf", [])) is None


def test_cutoff_for_recall_keeps_the_requested_share_of_positives():
    scores = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    labels = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=bool)

    cutoff = cutoffs.cutoff_for_recall(scores, labels, 0.9)

    assert cutoff == pytest.approx(0.2)
    assert (scores[labels] >= cutoff).mean() == pytest.approx(0.9)


def test_lowest_cutoff_with_precision_handles_non_monotonic_precision():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    labels = np.array([1, 0, 1, 1, 0, 0], dtype=bool)
    # precision by cutoff: 0.9 -> 1.0, 0.8 -> 0.5, 0.7 -> 0.67, 0.6 -> 0.75, 0.5 -> 0.6, 0.4 -> 0.5

    assert cutoffs.lowest_cutoff_with_precision(scores, labels, 0.7) == pytest.approx(0.6)
    assert cutoffs.lowest_cutoff_with_precision(scores, labels, 0.5) == pytest.approx(0.4)
    assert cutoffs.lowest_cutoff_with_precision(scores, labels, 1.01) is None


def test_lowest_cutoff_with_precision_keeps_tied_scores_together():
    scores = np.array([0.9, 0.5, 0.5, 0.5])
    labels = np.array([1, 1, 0, 0], dtype=bool)

    assert cutoffs.lowest_cutoff_with_precision(scores, labels, 0.6) == pytest.approx(0.9)


def test_select_cutoffs_applies_the_standard():
    rng = np.random.default_rng(0)
    met_labels = rng.random(400) < 0.3
    met_scores = np.clip(rng.normal(np.where(met_labels, 0.7, 0.3), 0.15), 0, 1)
    set_labels = rng.random(200) < 0.3
    set_scores = np.clip(rng.normal(np.where(set_labels, 0.75, 0.4), 0.2), 0, 1)

    result = cutoffs.select_cutoffs(met_scores, met_labels, set_scores, set_labels)

    assert result["met"]["recall"] >= 0.9 and not result["met"]["fallback"]
    assert result["set"]["precision"] >= result["met"]["precision"] and not result["set"]["fallback"]
    lower = np.unique(set_scores[set_scores < result["set"]["cutoff"]])
    assert all(cutoffs.precision_at(set_scores, set_labels, t) < result["met"]["precision"] for t in lower)


def test_select_cutoffs_falls_back_to_defaults_with_too_few_positives():
    scores = np.linspace(0, 1, 30)
    labels = scores > 0.8  # 6 positives

    result = cutoffs.select_cutoffs(scores, labels, scores, labels)

    assert result["met"]["fallback"] and result["met"]["cutoff"] == cutoffs.DEFAULT_MET_CUTOFF
    assert result["set"]["fallback"] and result["set"]["cutoff"] == cutoffs.DEFAULT_SET_CUTOFF


def test_held_out_chromosome_must_have_candidates(tmp_path):
    gtf = _gtf(tmp_path / "pos.gtf", [("chrY", "a", 1), ("chrY", "b", 1), ("chrY", "c", 1), ("chr1", "d", 1)])

    assert cutoffs.held_out_chromosome(gtf) == "chrY"
    assert cutoffs.held_out_chromosome(gtf, candidate_chromosomes={"chr1", "chr2"}) == "chr1"
    assert cutoffs.held_out_chromosome(gtf, candidate_chromosomes={"chr2"}) is None


def test_single_exon_cutoff_matches_the_precision_of_a_user_given_multi_exon_cutoff():
    rng = np.random.default_rng(0)
    met_labels = rng.random(400) < 0.3
    met_scores = np.clip(rng.normal(np.where(met_labels, 0.7, 0.3), 0.15), 0, 1)
    set_labels = rng.random(200) < 0.3
    set_scores = np.clip(rng.normal(np.where(set_labels, 0.75, 0.4), 0.2), 0, 1)

    result = cutoffs.select_cutoffs(met_scores, met_labels, set_scores, set_labels, met_cutoff=0.6)

    assert result["met"]["cutoff"] == 0.6 and result["met"]["user_specified"]
    assert result["met"]["precision"] == cutoffs.precision_at(met_scores, met_labels, 0.6)
    assert result["set"]["target_precision"] == result["met"]["precision"]
    assert result["set"]["precision"] >= result["met"]["precision"]


def test_single_exon_falls_back_when_no_multi_exon_candidate_passes_the_given_cutoff():
    scores = np.linspace(0.0, 0.5, 200)
    labels = np.arange(200) % 2 == 0

    result = cutoffs.select_cutoffs(scores, labels, scores, labels, met_cutoff=0.9)

    assert result["met"]["cutoff"] == 0.9
    assert result["set"]["fallback"] and result["set"]["cutoff"] == cutoffs.DEFAULT_SET_CUTOFF
    assert "reaches the multi-exon cutoff" in result["set"]["reason"]
