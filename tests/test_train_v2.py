"""Tests for model v2 training: feature lists, biotype-cleaned single-exon positives, bundle training."""

from pathlib import Path

import numpy as np
import pytest

from lamp.common.model_io import load_model_bundle
from lamp.common.types import ExonInfo, MergedTranscriptInfo
from lamp.feature_extraction.pool_features import MET_POOL_FEATURES
from lamp.training import cutoffs
from lamp.training.train_v2 import (
    clean_single_exon_positives,
    train_v2_bundle,
    v2_feature_names,
)

REPO = Path(__file__).resolve().parents[1]


def test_v2_feature_names_match_the_bundled_model():
    bundle = load_model_bundle(REPO / "lamp" / "data" / "ont_drna.zip")
    assert bundle["met_model"].feature_names_primary == v2_feature_names("met")
    assert bundle["set_model"].feature_names_primary == v2_feature_names("set")
    assert "norm_src_frac" not in v2_feature_names("met")
    assert "total_reads" not in v2_feature_names("set")


def _tx(tid, chrom, strand, exons, samples=("s1",)):
    return MergedTranscriptInfo(transcript_id=tid, chromosome=chrom, strand=strand, start=exons[0][0],
                                end=exons[-1][1], exons=[ExonInfo(s, e) for s, e in exons],
                                source_samples=set(samples))


def _gtf_line(chrom, feature, start, end, strand, tid, biotype):
    attrs = f'gene_id "g_{tid}"; transcript_id "{tid}"; transcript_type "{biotype}";'
    return f"{chrom}\tTEST\t{feature}\t{start}\t{end}\t.\t{strand}\t.\t{attrs}\n"


def test_clean_single_exon_positives_drops_pseudogene_and_short_rna_matches(tmp_path):
    gtf = tmp_path / "positives.gtf"
    lines = []
    for tid, start, end, biotype in (("lnc", 100, 1100, "lncRNA"), ("pg", 5000, 6000, "processed_pseudogene"),
                                     ("sn", 9000, 9150, "snRNA")):
        lines += [_gtf_line("c1", "transcript", start, end, "+", tid, biotype),
                  _gtf_line("c1", "exon", start, end, "+", tid, biotype)]
    gtf.write_text("".join(lines))
    candidates = {"a": _tx("a", "c1", "+", [(150, 1050)]), "b": _tx("b", "c1", "+", [(5100, 5900)]),
                  "c": _tx("c", "c1", "+", [(8950, 9200)])}
    assert clean_single_exon_positives(str(gtf), candidates, {"a", "b", "c"}) == {"a"}


def _toy_pool(tmp_path, layout=(("c1", 40, 16),), seed=0):
    """Candidates on each (chromosome, n_multi, n_single); every second candidate matches the positive GTF."""
    rng = np.random.default_rng(seed)
    multi, single, met_reads, set_reads, gtf, fasta = {}, {}, {}, {}, [], []
    for chrom, n_multi, n_single in layout:
        single_base = 1000 + n_multi * 4000 + 10_000
        genome = ["C"] * (single_base + n_single * 1500 + 1000)
        for i in range(n_multi):
            base = 1000 + i * 4000
            exons = [(base, base + 200), (base + 1000, base + 1200), (base + 2000, base + 2300)]
            for left, right in ((exons[0][1], exons[1][0]), (exons[1][1], exons[2][0])):
                genome[left:left + 2] = list("GT")
                genome[right - 3:right - 1] = list("AG")
            tid = f"{chrom}_M{i}"
            multi[tid] = _tx(tid, chrom, "+", exons, samples=[f"s{k}" for k in range(1 + i % 4)])
            positive = i % 2 == 0
            met_reads[tid] = {"total_reads": int(rng.integers(20, 60) if positive else rng.integers(1, 5)),
                              "unique_reads": 1, "num_samples_with_reads": 1 + i % 4, "mapq_mean": 50.0, "length": 700}
            if positive:
                gtf.append(_gtf_line(chrom, "transcript", base, base + 2300, "+", f"{chrom}_P{i}", "protein_coding"))
                gtf += [_gtf_line(chrom, "exon", s, e, "+", f"{chrom}_P{i}", "protein_coding") for s, e in exons]
        for j in range(n_single):
            start = single_base + j * 1500
            tid = f"{chrom}_S{j}"
            single[tid] = _tx(tid, chrom, "+", [(start, start + 800)])
            positive = j % 2 == 0
            set_reads[tid] = {"total_reads": 30 if positive else 2, "unique_reads": 1, "num_samples_with_reads": 2,
                              "mapq_mean": 55.0 if positive else 5.0, "length": 800}
            if positive:
                gtf += [_gtf_line(chrom, "transcript", start, start + 800, "+", f"{chrom}_Q{j}", "lncRNA"),
                        _gtf_line(chrom, "exon", start, start + 800, "+", f"{chrom}_Q{j}", "lncRNA")]
        fasta.append(f">{chrom}\n" + "".join(genome) + "\n")
    (tmp_path / "genome.fa").write_text("".join(fasta))
    (tmp_path / "pos.gtf").write_text("".join(gtf))
    return multi, single, met_reads, set_reads


def test_train_v2_bundle_produces_a_pipeline_compatible_model(tmp_path):
    multi, single, met_reads, set_reads = _toy_pool(tmp_path)
    result = train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"),
                             str(tmp_path / "genome.fa"), n_samples=4, output_model=str(tmp_path / "v2.zip"),
                             n_bags=2, met_cutoff=0.4, set_cutoff=0.6, n_jobs=1)
    bundle = load_model_bundle(tmp_path / "v2.zip")
    assert set(MET_POOL_FEATURES) & set(bundle["met_model"].feature_names_primary)
    assert bundle["met_model"].cutoff == 0.4 and bundle["set_model"].cutoff == 0.6
    assert result["n_positives"] == {"met": 20, "set": 8}
    assert bundle["met_model"].training_metadata["n_samples"] == 4
    assert bundle["met_model"].training_metadata["positive_gtf"] == "pos.gtf"  # file name only, no local path


def test_train_v2_bundle_rejects_cutoffs_outside_unit_interval(tmp_path):
    multi, single, met_reads, set_reads = _toy_pool(tmp_path)
    with pytest.raises(ValueError):
        train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                        n_samples=4, output_model=str(tmp_path / "v2.zip"), met_cutoff=1.5, n_bags=1, n_jobs=1)


def test_train_v2_bundle_chooses_cutoffs_on_the_held_out_chromosome(tmp_path, monkeypatch):
    monkeypatch.setattr(cutoffs, "MIN_MET_POSITIVES", 5)
    monkeypatch.setattr(cutoffs, "MIN_SET_POSITIVES", 3)
    multi, single, met_reads, set_reads = _toy_pool(tmp_path, layout=(("c1", 30, 12), ("c2", 20, 8)))

    result = train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"),
                             str(tmp_path / "genome.fa"), n_samples=4, output_model=str(tmp_path / "v2.zip"),
                             n_bags=2, n_jobs=1)

    bundle = load_model_bundle(tmp_path / "v2.zip")
    selection = bundle["met_model"].training_metadata["cutoff_selection"]
    assert selection == result["cutoff_selection"]
    assert selection["held_out_chromosome"] == "c1"
    assert not selection["met"]["fallback"] and selection["met"]["recall"] >= 0.9
    assert not selection["set"]["fallback"] and selection["set"]["precision"] >= selection["met"]["precision"]
    assert bundle["met_model"].cutoff == selection["met"]["cutoff"]
    assert bundle["set_model"].cutoff == selection["set"]["cutoff"]
    assert result["n_positives"] == {"met": 25, "set": 10}  # the final models use every chromosome


def test_train_v2_bundle_keeps_cutoffs_given_by_the_user(tmp_path):
    multi, single, met_reads, set_reads = _toy_pool(tmp_path, layout=(("c1", 30, 12), ("c2", 20, 8)))

    train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                    n_samples=4, output_model=str(tmp_path / "v2.zip"), n_bags=1, met_cutoff=0.4, set_cutoff=0.6,
                    n_jobs=1)

    bundle = load_model_bundle(tmp_path / "v2.zip")
    assert (bundle["met_model"].cutoff, bundle["set_model"].cutoff) == (0.4, 0.6)
    assert bundle["met_model"].training_metadata["cutoff_selection"] == {"method": "user-specified"}


def test_train_v2_bundle_falls_back_to_default_cutoffs_when_nothing_can_be_held_out(tmp_path):
    multi, single, met_reads, set_reads = _toy_pool(tmp_path)  # one chromosome: nothing left to train on

    train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                    n_samples=4, output_model=str(tmp_path / "v2.zip"), n_bags=1, n_jobs=1)

    bundle = load_model_bundle(tmp_path / "v2.zip")
    assert (bundle["met_model"].cutoff, bundle["set_model"].cutoff) == (cutoffs.DEFAULT_MET_CUTOFF,
                                                                         cutoffs.DEFAULT_SET_CUTOFF)
    selection = bundle["met_model"].training_metadata["cutoff_selection"]
    assert selection["met"]["fallback"] and selection["set"]["fallback"]


def test_cutoff_selection_never_trains_on_the_held_out_chromosome(tmp_path, monkeypatch):
    from lamp.training import train_v2

    monkeypatch.setattr(cutoffs, "MIN_MET_POSITIVES", 5)
    monkeypatch.setattr(cutoffs, "MIN_SET_POSITIVES", 3)
    trained_on = []
    original = train_v2.train_bagged_pu

    def recording(frame, *args, **kwargs):
        trained_on.append({tid.split("_")[0] for tid in frame.index})
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(train_v2, "train_bagged_pu", recording)
    multi, single, met_reads, set_reads = _toy_pool(tmp_path, layout=(("c1", 30, 12), ("c2", 20, 8)))

    train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                    n_samples=4, output_model=str(tmp_path / "v2.zip"), n_bags=1, n_jobs=1)

    assert trained_on == [{"c2"}, {"c2"}, {"c1", "c2"}, {"c1", "c2"}]  # held-out MET/SET, then final MET/SET


def test_single_exon_cutoff_follows_a_user_given_multi_exon_cutoff(tmp_path, monkeypatch):
    monkeypatch.setattr(cutoffs, "MIN_MET_POSITIVES", 5)
    monkeypatch.setattr(cutoffs, "MIN_SET_POSITIVES", 3)
    multi, single, met_reads, set_reads = _toy_pool(tmp_path, layout=(("c1", 30, 12), ("c2", 20, 8)))

    result = train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"),
                             str(tmp_path / "genome.fa"), n_samples=4, output_model=str(tmp_path / "v2.zip"),
                             n_bags=2, met_cutoff=0.3, n_jobs=1)

    selection = result["cutoff_selection"]
    assert selection["met"]["cutoff"] == 0.3 and selection["user_specified"] == ["met"]
    assert selection["met"]["precision"] == selection["met"]["precision"]  # not NaN: candidates are kept
    assert selection["set"]["target_precision"] == selection["met"]["precision"]
    assert load_model_bundle(tmp_path / "v2.zip")["met_model"].cutoff == 0.3


def _without(gtf, marker):
    gtf.write_text("".join(line for line in gtf.read_text().splitlines(keepends=True) if marker not in line))


def test_training_stops_before_any_bag_without_multi_exon_positives(tmp_path, monkeypatch):
    multi, single, met_reads, set_reads = _toy_pool(tmp_path)
    _without(tmp_path / "pos.gtf", "_P")

    def no_training(*args, **kwargs):
        raise AssertionError("a model was trained")

    monkeypatch.setattr("lamp.training.train_v2.train_bagged_pu", no_training)
    with pytest.raises(ValueError, match="multi-exon.*--positive-gtf"):
        train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                        n_samples=4, output_model=str(tmp_path / "v2.zip"), n_bags=1, n_jobs=1)


def test_single_exon_model_falls_back_when_no_single_exon_candidate_matches(tmp_path):
    multi, single, met_reads, set_reads = _toy_pool(tmp_path)
    _without(tmp_path / "pos.gtf", "_Q")  # e.g. an assembler that reconstructed none of the single-exon positives

    train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                    n_samples=4, output_model=str(tmp_path / "v2.zip"), n_bags=2, met_cutoff=0.4, n_jobs=1)

    assert "bundled" in load_model_bundle(tmp_path / "v2.zip")["set_model"].training_metadata["threshold_source"]


def test_excluding_every_positive_chromosome_is_named_as_the_cause(tmp_path):
    multi, single, met_reads, set_reads = _toy_pool(tmp_path)

    with pytest.raises(ValueError, match="--exclude-chromosomes"):
        train_v2_bundle(met_reads, set_reads, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                        n_samples=4, output_model=str(tmp_path / "v2.zip"), n_bags=1, n_jobs=1,
                        exclude_chromosomes=["c1"])


def test_lamp_train_checks_positives_before_mapping_reads(tmp_path, monkeypatch):
    from lamp.run_model_training import ModelTrainingPipeline

    def exon(tid, start, end):
        return f'c1\tT\texon\t{start}\t{end}\t.\t+\t.\tgene_id "g"; transcript_id "{tid}";\n'

    sample = [exon("m1", 100, 300), exon("m1", 1000, 1300), exon("m2", 3000, 3300), exon("m2", 4000, 4300),
              exon("s1", 8000, 9000)]
    (tmp_path / "a.gtf").write_text("".join(sample))
    elsewhere = exon("p", 50000, 50300) + exon("p", 60000, 60300)  # no multi-exon candidate matches a positive
    (tmp_path / "pos.gtf").write_text(sample[4] + elsewhere)
    (tmp_path / "a.fq").write_text("")
    (tmp_path / "g.fa").write_text(">c1\n" + "A" * 100_000 + "\n")
    monkeypatch.setattr(ModelTrainingPipeline, "run_alignment", lambda self: pytest.fail("reads were mapped"))
    pipeline = ModelTrainingPipeline([str(tmp_path / "a.gtf")], [str(tmp_path / "a.fq")], str(tmp_path / "g.fa"),
                                     str(tmp_path / "out"), threads=1, train_model=True,
                                     positive_gtf=str(tmp_path / "pos.gtf"))

    with pytest.raises(ValueError, match="0 multi-exon candidates match --positive-gtf"):
        pipeline.run_full_pipeline()


def test_single_exon_model_falls_back_to_the_bundled_one_without_single_exon_reads(tmp_path):
    multi, single, met_reads, _ = _toy_pool(tmp_path)  # single-exon candidates exist, but none has reads

    result = train_v2_bundle(met_reads, {}, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                             n_samples=4, output_model=str(tmp_path / "v2.zip"), n_bags=2, met_cutoff=0.4,
                             n_jobs=1)

    trained = load_model_bundle(tmp_path / "v2.zip")
    bundled = load_model_bundle(REPO / "lamp" / "data" / "ont_drna.zip")
    assert trained["set_model"].feature_names_primary == bundled["set_model"].feature_names_primary
    assert trained["set_model"].cutoff == bundled["set_model"].cutoff
    assert "bundled" in trained["set_model"].training_metadata["threshold_source"]
    assert result["n_positives"]["set"] == 0


def test_multi_exon_model_without_reads_is_a_clear_error(tmp_path):
    multi, single, _, set_reads = _toy_pool(tmp_path)

    with pytest.raises(ValueError, match="multi-exon candidates with read support"):
        train_v2_bundle({}, set_reads, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                        n_samples=4, output_model=str(tmp_path / "v2.zip"), n_bags=2, met_cutoff=0.4, n_jobs=1)


def test_single_exon_fallback_uses_the_model_of_the_platform(tmp_path):
    from lamp.common.model_io import PLATFORM_MODELS

    multi, single, met_reads, _ = _toy_pool(tmp_path)
    train_v2_bundle(met_reads, {}, multi, single, str(tmp_path / "pos.gtf"), str(tmp_path / "genome.fa"),
                    n_samples=4, output_model=str(tmp_path / "v2.zip"), n_bags=2, met_cutoff=0.4, n_jobs=1,
                    fallback_model=PLATFORM_MODELS["pacbio"])

    trained = load_model_bundle(tmp_path / "v2.zip")["set_model"]
    pacbio = load_model_bundle(PLATFORM_MODELS["pacbio"])["set_model"]
    assert trained.cutoff == pacbio.cutoff
    first_trees = [model.model_primary.members[0].get_booster().get_dump(dump_format="json")
                   for model in (trained, pacbio)]
    assert first_trees[0] == first_trees[1]
