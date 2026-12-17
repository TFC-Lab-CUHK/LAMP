"""Tests for candidate-pool features (splice motifs, junction support, fragment families, context)."""

import os

import pytest

from lamp.common.types import ExonInfo, MergedTranscriptInfo
from lamp.feature_extraction.pool_features import (
    MET_POOL_FEATURES,
    SET_POOL_FEATURES,
    compute_pool_features,
)

GENOME_LENGTH = 400


def _genome(tmp_path):
    seq = ["C"] * GENOME_LENGTH
    # + strand GT..AG introns for exon chain (10-50)(101-150)(201-250); 1-based coordinates
    for pos, base in ((51, "G"), (52, "T"), (99, "A"), (100, "G"), (151, "G"), (152, "T"), (199, "A"), (200, "G")):
        seq[pos - 1] = base
    path = tmp_path / "genome.fa"
    path.write_text(">c1\n" + "".join(seq) + "\n")
    return path


def _tx(tid, strand, exons, samples):
    return MergedTranscriptInfo(
        transcript_id=tid, chromosome="c1", strand=strand, start=exons[0][0], end=exons[-1][1],
        exons=[ExonInfo(s, e) for s, e in exons], source_samples=set(samples),
    )


def _reads(total, samples):
    return {"total_reads": total, "unique_reads": total, "num_samples_with_reads": samples}


@pytest.fixture
def pool(tmp_path):
    multi = {
        "A": _tx("A", "+", [(10, 50), (101, 150), (201, 250)], {"s1", "s2", "s3", "s4"}),
        "B": _tx("B", "+", [(120, 150), (201, 260)], {"s1"}),             # 5'-truncated sub-chain of A
        "C": _tx("C", "+", [(10, 52), (101, 150)], {"s2"}),                # donor shifted 2 bp from A's
        "D": _tx("D", "-", [(10, 50), (101, 150), (201, 250)], {"s3"}),   # A's introns on the wrong strand
    }
    single = {"S": _tx("S", "+", [(210, 240)], {"s1"})}
    met_reads = {"A": _reads(30, 4), "B": _reads(5, 1), "C": _reads(2, 1), "D": _reads(1, 1)}
    set_reads = {"S": _reads(3, 1)}
    return compute_pool_features(multi, single, met_reads, set_reads, n_samples=4, genome_fasta=str(_genome(tmp_path)))


def test_every_candidate_gets_the_full_feature_vector(pool):
    met, set_ = pool
    assert set(met) == {"A", "B", "C", "D"}
    assert set(set_) == {"S"}
    for features in met.values():
        assert set(MET_POOL_FEATURES) <= set(features)
    assert set(SET_POOL_FEATURES) <= set(set_["S"])


def test_splice_motifs_detect_wrong_strand_chains(pool):
    met, _ = pool
    assert met["A"]["motif_frac_canonical"] == 1.0
    assert met["A"]["motif_frac_canonical_flipped"] == 0.0
    assert met["D"]["motif_frac_canonical"] == 0.0
    assert met["D"]["motif_frac_canonical_flipped"] == 1.0
    assert met["C"]["motif_n_noncanonical"] == 1


def test_fragment_family_relations(pool):
    met, _ = pool
    assert met["A"]["fam_n_parents"] == 0
    assert met["A"]["fam_family_share"] == 1.0
    assert met["B"]["fam_n_parents"] == 1
    assert met["B"]["fam_missing_5p"] == 1
    assert met["B"]["fam_missing_3p"] == 0
    assert met["B"]["fam_tss_extension"] == 101 - 120      # starts 19 bp inside the parent's exon
    assert met["B"]["fam_family_share"] == pytest.approx((5 + 0.5) / (5 + 30 + 1))


def test_junction_support_and_near_duplicate_competition(pool):
    met, _ = pool
    assert met["C"]["junc_n_stronger_near"] == 1
    assert met["C"]["junc_max_stronger_near"] == pytest.approx(30 / 3)
    assert met["A"]["junc_n_stronger_near"] == 0
    # intron (150, 201) is used by A and B, which come from samples s1-s4
    assert met["B"]["junc_min_sample_frac"] == 1.0
    assert met["C"]["junc_min_sample_frac"] == 0.25


def test_sample_count_normalisation(pool):
    met, _ = pool
    assert met["A"]["norm_frac_samples_reads"] == 1.0
    assert met["B"]["norm_frac_samples_reads"] == 0.25


def test_single_exon_overlap_with_multi_exon_terminal_exon(pool):
    _, set_ = pool
    assert set_["S"]["mono_exonic_frac"] == 1.0
    assert set_["S"]["mono_terminal_frac"] == 1.0
    assert set_["S"]["mono_intronic_frac"] == 0.0


def test_unscored_candidates_count_as_zero_reads(tmp_path):
    multi = {"A": _tx("A", "+", [(10, 50), (101, 150)], {"s1"})}
    met, set_ = compute_pool_features(multi, {}, {}, {}, n_samples=1, genome_fasta=str(_genome(tmp_path)))
    assert met["A"]["norm_reads_per_sample"] == 0.0
    assert set_ == {}


def test_empty_candidate_pools_return_empty_features(tmp_path):
    met, set_ = compute_pool_features({}, {}, {}, {}, n_samples=2, genome_fasta=str(_genome(tmp_path)))
    assert met == {} and set_ == {}


def test_pool_cache_signature_tracks_inputs_that_change_features(tmp_path):
    from lamp.feature_extraction.pool_features import pool_cache_signature

    genome = str(_genome(tmp_path))
    multi = {"A": _tx("A", "+", [(10, 50), (101, 150)], {"s1"})}
    base = pool_cache_signature(2, genome, multi, {}, {"A": _reads(5, 1)}, {})
    assert base == pool_cache_signature(2, genome, multi, {}, {"A": _reads(5, 1)}, {})
    assert base != pool_cache_signature(3, genome, multi, {}, {"A": _reads(5, 1)}, {})
    assert base != pool_cache_signature(2, genome, multi, {}, {"A": _reads(9, 1)}, {})


def _spliced_pool(genome):
    multi = {"A": _tx("A", "+", [(10, 50), (101, 150), (201, 250)], {"s1"})}
    met, _ = compute_pool_features(multi, {}, {"A": _reads(5, 1)}, {}, n_samples=1, genome_fasta=str(genome))
    return met


def test_unindexed_genome_in_a_read_only_directory(tmp_path):
    genome_dir = tmp_path / "shared"
    genome_dir.mkdir()
    genome = _genome(genome_dir)
    genome_dir.chmod(0o555)  # e.g. a shared reference directory; no .fai can be written next to the genome
    try:
        met = _spliced_pool(genome)
    finally:
        genome_dir.chmod(0o755)

    assert met["A"]["motif_frac_canonical"] == 1.0
    assert [path.name for path in genome_dir.iterdir()] == ["genome.fa"]


def test_index_older_than_the_genome_is_not_trusted(tmp_path):
    import os

    genome = _genome(tmp_path)
    stale = tmp_path / "genome.fa.fai"
    stale.write_text(f"c1\t{GENOME_LENGTH}\t9\t{GENOME_LENGTH}\t{GENOME_LENGTH + 1}\n")  # wrong offset
    os.utime(stale, (genome.stat().st_mtime - 60,) * 2)

    assert _spliced_pool(genome)["A"]["motif_frac_canonical"] == 1.0


def test_index_of_a_replaced_genome_is_detected_whatever_its_age(tmp_path):
    genome = _genome(tmp_path)
    stale = tmp_path / "genome.fa.fai"
    stale.write_text(f"c1\t{GENOME_LENGTH}\t9\t{GENOME_LENGTH}\t{GENOME_LENGTH + 1}\n")  # wrong offset
    os.utime(stale, (genome.stat().st_mtime + 60,) * 2)  # e.g. genome replaced with `cp -p`

    assert _spliced_pool(genome)["A"]["motif_frac_canonical"] == 1.0


def test_genome_with_uneven_line_lengths(tmp_path):
    sequence = _genome(tmp_path).read_text().split("\n")[1]
    lines, position = [], 0
    for width in (70, 30, 100, 50) * 10:  # within one record: samtools faidx cannot index this
        lines.append(sequence[position:position + width])
        position += width
    uneven = tmp_path / "uneven" / "genome.fa"
    uneven.parent.mkdir()
    uneven.write_text(">c1\n" + "\n".join(line for line in lines if line) + "\n")

    assert _spliced_pool(uneven)["A"]["motif_frac_canonical"] == 1.0
