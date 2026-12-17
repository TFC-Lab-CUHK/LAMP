"""Tests for the bagged PU model (v2) and its compatibility with LAMP inference/post-filtering."""

import numpy as np
import pandas as pd
import pytest

from lamp.common.model_io import load_model_bundle, save_model_bundle
from lamp.core.bagged_pu import (
    BaggedClassifier,
    BaggedPUModel,
    train_bagged_pu,
    validate_cutoff,
)
from lamp.core.post_filtering import PostFilter
from lamp.core.pu_prediction import PUModelPredictor


class Constant:
    def __init__(self, p):
        self.p = p
        self.feature_importances_ = np.array([p, 1 - p])

    def predict_proba(self, X):
        n = len(np.asarray(X))
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


def _model(cutoff=0.6, features=("f1", "f2")):
    return BaggedPUModel(classifier=BaggedClassifier([Constant(0.2), Constant(0.6)]),
                         feature_names=list(features), cutoff=cutoff, metadata={"note": "test"})


def _trained_model(cutoff=0.6):
    """A real two-bag model with tiny XGBoost members, so it can be saved in the bundle format."""
    rng = np.random.default_rng(1)
    labels = np.zeros(200, dtype=bool)
    labels[:50] = True
    X = pd.DataFrame({"f1": labels + rng.normal(0, 0.3, 200), "f2": rng.normal(0, 1, 200)})
    return train_bagged_pu(X, labels, ["f1", "f2"], n_bags=2, cutoff=cutoff, seed=3, n_jobs=1,
                           xgb_params={"n_estimators": 5})


def test_bagged_classifier_averages_member_probabilities():
    clf = BaggedClassifier([Constant(0.2), Constant(0.6)])
    np.testing.assert_allclose(clf.predict_proba(np.zeros((3, 2)))[:, 1], 0.4)
    np.testing.assert_allclose(clf.feature_importances_, [0.4, 0.6])


def test_bagged_model_exposes_the_inference_contract_and_round_trips(tmp_path):
    bundle = {"met_model": _trained_model(), "set_model": _trained_model(cutoff=0.8)}
    path = save_model_bundle(bundle, tmp_path / "model.zip")
    reloaded = load_model_bundle(path)
    X = np.random.default_rng(2).normal(size=(50, 2))
    np.testing.assert_array_equal(reloaded["met_model"].model_primary.predict_proba(X),
                                  bundle["met_model"].model_primary.predict_proba(X))
    met, set_ = reloaded["met_model"], reloaded["set_model"]
    assert met.performance_primary["optimal_threshold"] == 0.6
    assert set_.performance_primary["optimal_threshold"] == 0.8
    assert met.feature_names_primary == ["f1", "f2"]
    np.testing.assert_allclose(met.scaler_primary.transform([[1, 2]]), [[1.0, 2.0]])


def test_train_bagged_pu_ranks_positives_above_unlabeled_and_is_deterministic():
    rng = np.random.default_rng(0)
    n = 600
    labels = np.zeros(n, dtype=bool)
    labels[:150] = True
    X = pd.DataFrame({"signal": np.where(labels, 1.0, 0.0) + rng.normal(0, 0.3, n),
                      "noise": rng.normal(0, 1, n)})
    model_a = train_bagged_pu(X, labels, ["signal", "noise"], n_bags=3, cutoff=0.5, seed=7, n_jobs=1)
    model_b = train_bagged_pu(X, labels, ["signal", "noise"], n_bags=3, cutoff=0.5, seed=7, n_jobs=1)
    scores = model_a.model_primary.predict_proba(X.to_numpy())[:, 1]
    assert scores[labels].mean() > scores[~labels].mean() + 0.3
    np.testing.assert_array_equal(scores, model_b.model_primary.predict_proba(X.to_numpy())[:, 1])
    assert model_a.performance_primary["n_train_pos"] == 150
    assert model_a.training_metadata["n_bags"] == 3


def test_predictor_reports_support_columns_even_when_model_does_not_use_them():
    predictor = PUModelPredictor(_model(features=("f1", "f2")))
    features = {
        "low": {"f1": 0.0, "f2": 1.0, "total_reads": 3, "num_samples_with_reads": 1, "length": 900,
                "unique_map_ratio": 1.0},
        "high": {"f1": 1.0, "f2": 0.0, "total_reads": 50, "num_samples_with_reads": 4, "length": 1500,
                 "unique_map_ratio": 0.9},
    }
    results = predictor.predict(features).set_index("transcript_id")
    assert results.loc["low", "total_reads"] == 3
    assert results.loc["high", "num_samples_with_reads"] == 4
    assert results["model_used"].tolist() == ["primary", "primary"]
    np.testing.assert_allclose(results.confidence_score, 0.4)


def test_post_filter_applies_the_cutoff_of_each_transcript_type():
    pf = PostFilter.__new__(PostFilter)
    pf.cutoff_met, pf.cutoff_set = 0.5, 0.7
    pu_df = pd.DataFrame([
        {"transcript_id": "m", "transcript_type": "multi_exon", "model_used": "primary",
         "confidence_score": 0.6, "total_reads": 2, "num_samples_with_reads": 1, "length": 1000,
         "unique_map_ratio": 1.0},
        {"transcript_id": "s", "transcript_type": "single_exon", "model_used": "primary",
         "confidence_score": 0.6, "total_reads": 2, "num_samples_with_reads": 1, "length": 1000,
         "unique_map_ratio": 1.0},
    ])
    metrics = pf._build_transcript_metrics(pu_df)
    assert metrics["m"].pass_confidence_filter
    assert not metrics["s"].pass_confidence_filter


def test_post_filter_cutoff_overrides_replace_model_cutoffs(tmp_path):
    bundle = {"met_model": _trained_model(cutoff=0.6), "set_model": _trained_model(cutoff=0.8)}
    model_path = save_model_bundle(bundle, tmp_path / "model.zip")
    genome = tmp_path / "g.fa"
    genome.write_text(">c1\nACGT\n")

    default = PostFilter(str(model_path), str(genome), str(tmp_path / "out"))
    assert (default.cutoff_met, default.cutoff_set) == (0.6, 0.8)

    overridden = PostFilter(str(model_path), str(genome), str(tmp_path / "out"), met_cutoff=0.4, set_cutoff=0.9)
    assert (overridden.cutoff_met, overridden.cutoff_set) == (0.4, 0.9)


def test_cutoffs_must_lie_strictly_inside_the_unit_interval(tmp_path):
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            validate_cutoff("cutoff", bad)
    bundle = {"met_model": _trained_model(), "set_model": _trained_model()}
    model_path = save_model_bundle(bundle, tmp_path / "model.zip")
    genome = tmp_path / "g.fa"
    genome.write_text(">c1\nACGT\n")
    with pytest.raises(ValueError):
        PostFilter(str(model_path), str(genome), str(tmp_path / "out"), met_cutoff=0.0)


def test_post_filter_writes_predictions_without_multi_exon_structures(tmp_path):
    bundle = {"met_model": _trained_model(cutoff=0.6), "set_model": _trained_model(cutoff=0.8)}
    model_path = save_model_bundle(bundle, tmp_path / "model.zip")
    genome = tmp_path / "g.fa"
    genome.write_text(">c1\nACGT\n")
    pf = PostFilter(str(model_path), str(genome), str(tmp_path / "out"))
    pu_df = pd.DataFrame([{"transcript_id": "t1", "transcript_type": "multi_exon", "model_used": "primary",
                           "confidence_score": 0.9, "total_reads": 5, "num_samples_with_reads": 1, "length": 1000,
                           "unique_map_ratio": 1.0}])

    metrics = pf.apply_filtering(pu_df, {"L1": ["t1"]})

    written = pd.read_csv(tmp_path / "out" / PostFilter.PREDICTION_FILENAME, sep="\t")
    assert written.transcript_id.tolist() == ["t1"]
    assert metrics["t1"].pass_confidence_filter
