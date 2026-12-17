import json
import pickle
import re
import zipfile

import numpy as np
import pytest

from lamp.common.model_io import load_model_bundle, save_model_bundle
from lamp.run_lamp import DEFAULT_MODEL


def _predictions(model, rows: int = 2000) -> np.ndarray:
    """Probabilities on fixed random inputs (scaler + classifier, as at inference)."""
    X = np.random.default_rng(0).normal(size=(rows, len(model.feature_names_primary)))
    return model.model_primary.predict_proba(model.scaler_primary.transform(X))


def assert_same_state(a, b, path="bundle"):
    """Exact, dtype-aware structural equality of two loaded bundles."""
    assert type(a) is type(b), (path, type(a), type(b))
    if hasattr(a, "get_booster"):
        assert a.get_booster().get_dump(dump_format="json") == b.get_booster().get_dump(dump_format="json"), path
        assert_same_state(a.get_params(), b.get_params(), f"{path}.params")
        assert a.n_classes_ == b.n_classes_, path
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True), path
    elif isinstance(a, dict):
        assert list(a) == list(b), path
        for key in a:
            assert_same_state(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same_state(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and np.isnan(a):
        assert np.isnan(b), path
    elif hasattr(a, "__dict__"):
        assert_same_state(vars(a), vars(b), path)
    else:
        assert a == b, (path, a, b)


def test_round_trip_keeps_state_and_predictions(tmp_path):
    original = load_model_bundle(DEFAULT_MODEL)
    save_model_bundle(original, tmp_path / "copy.zip")
    again = load_model_bundle(tmp_path / "copy.zip")

    assert_same_state(original, again)
    for key in ("met_model", "set_model"):
        assert np.array_equal(_predictions(original[key]), _predictions(again[key])), key


def test_bundle_file_holds_only_json_xgboost_and_npy():
    with zipfile.ZipFile(DEFAULT_MODEL) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read("bundle.json"))

    assert manifest["format"] == "lamp-model-bundle"
    assert all(re.fullmatch(r"bundle\.json|boosters/\d{4}\.ubj|arrays/\d{4}\.npy", n) for n in names), names


def test_loading_never_unpickles(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("pickle used while loading a model bundle")

    monkeypatch.setattr(pickle, "load", refuse)
    monkeypatch.setattr(pickle, "loads", refuse)
    monkeypatch.setattr(pickle, "Unpickler", refuse)

    assert set(load_model_bundle(DEFAULT_MODEL)) >= {"met_model", "set_model"}


def test_numpy_values_keep_their_types(tmp_path):
    bundle = load_model_bundle(DEFAULT_MODEL)
    model = bundle["met_model"]
    model.performance_primary["optimal_threshold"] = np.float32(0.35)
    model.training_metadata["extra"] = {"count": np.int64(7), "weights": np.arange(3, dtype=np.float32)}
    save_model_bundle(bundle, tmp_path / "copy.zip")
    again = load_model_bundle(tmp_path / "copy.zip")["met_model"]

    assert type(again.performance_primary["optimal_threshold"]) is np.float32
    assert type(again.training_metadata["extra"]["count"]) is np.int64
    assert again.training_metadata["extra"]["weights"].dtype == np.float32


def test_saving_is_byte_reproducible(tmp_path):
    bundle = load_model_bundle(DEFAULT_MODEL)
    save_model_bundle(bundle, tmp_path / "a.zip")
    save_model_bundle(bundle, tmp_path / "b.zip")

    assert (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes()


def test_bundles_missing_inference_attributes_are_not_saved(tmp_path):
    bundle = load_model_bundle(DEFAULT_MODEL)
    del bundle["set_model"].feature_names_primary

    with pytest.raises(ValueError, match="feature_names_primary"):
        save_model_bundle(bundle, tmp_path / "broken.zip")


def test_files_that_are_not_bundles_are_rejected(tmp_path):
    with open(tmp_path / "model.pkl", "wb") as handle:
        pickle.dump({"met_model": None, "set_model": None}, handle)

    with pytest.raises(ValueError, match="not a LAMP model bundle"):
        load_model_bundle(tmp_path / "model.pkl")


def test_classes_outside_the_allowlist_are_rejected(tmp_path):
    manifest = {"format": "lamp-model-bundle", "format_version": 1,
                "bundle": {"__lamp__": "object", "class": "os.system", "state": {"__lamp__": "dict", "items": {}}}}
    with zipfile.ZipFile(tmp_path / "evil.zip", "w") as archive:
        archive.writestr("bundle.json", json.dumps(manifest))

    with pytest.raises(ValueError, match="not allowed"):
        load_model_bundle(tmp_path / "evil.zip")


def _strict_json(text):
    def reject(constant):
        raise ValueError(f"non-standard JSON constant {constant}")
    return json.loads(text, parse_constant=reject)


def test_bundle_json_is_strict_json():
    with zipfile.ZipFile(DEFAULT_MODEL) as archive:
        _strict_json(archive.read("bundle.json"))


def test_non_finite_numbers_round_trip(tmp_path):
    bundle = load_model_bundle(DEFAULT_MODEL)
    bundle["met_model"].training_metadata["special"] = [float("nan"), float("inf"), -float("inf"), np.float32("nan")]
    save_model_bundle(bundle, tmp_path / "copy.zip")
    with zipfile.ZipFile(tmp_path / "copy.zip") as archive:
        _strict_json(archive.read("bundle.json"))

    special = load_model_bundle(tmp_path / "copy.zip")["met_model"].training_metadata["special"]

    assert np.isnan(special[0]) and special[1] == float("inf") and special[2] == -float("inf")
    assert type(special[3]) is np.float32 and np.isnan(special[3])
