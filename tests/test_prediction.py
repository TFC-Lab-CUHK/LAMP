from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from lamp.common.model_io import load_model_bundle
from lamp.core.prioritizer import TranscriptPrioritizer
from lamp.core.pu_prediction import PUModelPredictor


@dataclass
class FeatureRecord:
    transcript_id: str
    length: int
    total_reads: int
    unique_map_ratio: float
    samples_with_support: set = field(default_factory=set)


class RecordingScaler:
    def __init__(self):
        self.calls = []

    def transform(self, values):
        arr = np.asarray(values, dtype=float)
        self.calls.append(arr.copy())
        return arr


class ConstantProbabilityModel:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, values):
        values = np.asarray(values)
        return np.column_stack([
            np.full(len(values), 1.0 - self.probability),
            np.full(len(values), self.probability),
        ])


class FakeModel:
    def __init__(self):
        self.model_primary = ConstantProbabilityModel(0.8)
        self.scaler_primary = RecordingScaler()
        self.feature_names_primary = ["length", "total_reads", "missing_feature"]


def test_prepare_features_preserves_order_and_fills_missing_features():
    predictor = PUModelPredictor(FakeModel())
    features = {
        "tx1": FeatureRecord("ignored", length=100, total_reads=5, unique_map_ratio=0.5),
    }

    df = predictor.prepare_features(features, ["missing_feature", "length", "total_reads"])

    assert list(df.index) == ["tx1"]
    assert list(df.columns) == ["missing_feature", "length", "total_reads"]
    assert df.loc["tx1"].tolist() == [0, 100, 5]


def test_predict_scores_every_transcript_with_the_model_features_in_order():
    model = FakeModel()
    predictor = PUModelPredictor(model)
    features = {
        "a": FeatureRecord("a", length=100, total_reads=5, unique_map_ratio=0.25),
        "b": FeatureRecord("b", length=200, total_reads=20, unique_map_ratio=0.75),
    }

    results = predictor.predict(features)

    assert results["transcript_id"].tolist() == ["a", "b"]
    assert results["confidence_score"].tolist() == [0.8, 0.8]
    assert results["model_used"].tolist() == ["primary", "primary"]
    assert results["total_reads"].tolist() == [5, 20]
    np.testing.assert_array_equal(model.scaler_primary.calls[0], [[100.0, 5.0, 0.0], [200.0, 20.0, 0.0]])


class FakePredictor:
    def __init__(self, rows):
        self.rows = rows

    def predict(self, features):
        return pd.DataFrame(self.rows)


def test_prioritization_concatenates_met_before_set_results():
    prioritizer = TranscriptPrioritizer.__new__(TranscriptPrioritizer)
    prioritizer.met_predictor = FakePredictor([
        {"transcript_id": "met1", "confidence_score": 0.9, "model_used": "primary"},
    ])
    prioritizer.set_predictor = FakePredictor([
        {"transcript_id": "set1", "confidence_score": 0.7, "model_used": "primary"},
    ])

    results = prioritizer.run_prioritization({"met1": object()}, {"set1": object()})

    assert results["transcript_id"].tolist() == ["met1", "set1"]
    assert results["transcript_type"].tolist() == ["multi_exon", "single_exon"]


def test_prioritization_returns_empty_dataframe_for_empty_inputs():
    prioritizer = TranscriptPrioritizer.__new__(TranscriptPrioritizer)
    prioritizer.met_predictor = FakePredictor([])
    prioritizer.set_predictor = FakePredictor([])

    results = prioritizer.run_prioritization({}, {})

    assert results.empty


def test_bundled_pretrained_model_loads():
    models = load_model_bundle(Path(__file__).resolve().parents[1] / "lamp" / "data" / "ont_drna.zip")

    assert set(models) >= {"met_model", "set_model"}
    assert type(models["met_model"]).__name__ == "BaggedPUModel"
