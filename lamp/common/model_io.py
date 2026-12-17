"""Model bundle I/O.

A LAMP model bundle is a zip file:

- ``bundle.json``: the object tree (classes, attributes, metadata), plus the library versions that wrote it;
- ``boosters/NNNN.ubj``: each XGBoost model in XGBoost's own UBJSON model format, which newer XGBoost
  releases keep loading;
- ``arrays/NNNN.npy``: numeric arrays, if any, read with ``allow_pickle=False``.

Loading rebuilds only allow-listed classes and never unpickles, so opening a bundle cannot run code and does not
depend on pickle compatibility between library versions.
"""

import importlib
import io
import json
import logging
import math
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = "lamp-model-bundle"
_MODEL_DIR = Path(__file__).resolve().parents[1] / "data"
PLATFORM_MODELS = {  # models shipped with LAMP, by sequencing data type
    "ont-drna": _MODEL_DIR / "ont_drna.zip",
    "ont-cdna": _MODEL_DIR / "ont_cdna.zip",
    "pacbio": _MODEL_DIR / "pacbio.zip",
}
BUNDLED_MODEL = PLATFORM_MODELS["ont-drna"]  # the default model
BUNDLE_FORMAT_VERSION = 1
BUNDLE_KEYS = ("met_model", "set_model")
REQUIRED_MODEL_ATTRIBUTES = ("model_primary", "scaler_primary", "feature_names_primary", "performance_primary")
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)  # fixed timestamps: saving the same model twice gives identical bytes
_ALLOWED_CLASSES = frozenset({
    "lamp.core.bagged_pu.BaggedPUModel",
    "lamp.core.bagged_pu.BaggedClassifier",
    "lamp.core.bagged_pu.IdentityScaler",
})


def _class_name(obj: Any) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _write(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=_ZIP_DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, data)


class _Writer:
    """Encodes an object tree as JSON, storing XGBoost models and numeric arrays as separate zip members."""

    def __init__(self, archive: zipfile.ZipFile):
        self.archive = archive
        self.counts = {"boosters": 0, "arrays": 0}

    def _add(self, kind: str, suffix: str, data: bytes) -> str:
        name = f"{kind}/{self.counts[kind]:04d}.{suffix}"
        self.counts[kind] += 1
        _write(self.archive, name, data)
        return name

    def encode(self, obj: Any) -> Any:
        from xgboost import XGBClassifier

        if isinstance(obj, np.generic):  # before float: np.float64 subclasses float
            return {"__lamp__": "np.scalar", "dtype": obj.dtype.str, "value": self.encode(obj.item())}
        if isinstance(obj, float) and not math.isfinite(obj):  # NaN/inf are not valid JSON
            return {"__lamp__": "float", "value": repr(obj)}
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, np.ndarray):
            buffer = io.BytesIO()
            np.save(buffer, obj, allow_pickle=False)
            return {"__lamp__": "np.ndarray", "path": self._add("arrays", "npy", buffer.getvalue())}
        if isinstance(obj, list):
            return [self.encode(value) for value in obj]
        if isinstance(obj, tuple):
            return {"__lamp__": "tuple", "items": [self.encode(value) for value in obj]}
        if isinstance(obj, dict):
            if all(isinstance(key, str) for key in obj):
                return {"__lamp__": "dict", "items": {key: self.encode(value) for key, value in obj.items()}}
            return {"__lamp__": "dict", "pairs": [[self.encode(k), self.encode(v)] for k, v in obj.items()]}
        if type(obj) is XGBClassifier:
            return self._xgboost(obj)
        if _class_name(obj) in _ALLOWED_CLASSES:
            return {"__lamp__": "object", "class": _class_name(obj), "state": self.encode(dict(vars(obj)))}
        raise TypeError(f"cannot store {_class_name(obj)} in a LAMP model bundle")

    def _xgboost(self, model: Any) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.ubj"
            model.save_model(str(path))  # sklearn wrapper: also stores the estimator type for load_model
            raw = path.read_bytes()
        return {"__lamp__": "xgboost.XGBClassifier", "params": self.encode(model.get_params()),
                "booster": self._add("boosters", "ubj", raw)}


class _Reader:
    """Rebuilds an object tree written by ``_Writer``; only allow-listed classes are instantiated."""

    def __init__(self, archive: zipfile.ZipFile):
        self.archive = archive

    def decode(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self.decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        tag = value.get("__lamp__")
        if tag == "dict":
            if "items" in value:
                return {key: self.decode(item) for key, item in value["items"].items()}
            return {self.decode(key): self.decode(item) for key, item in value["pairs"]}
        if tag == "tuple":
            return tuple(self.decode(item) for item in value["items"])
        if tag == "np.scalar":
            return np.dtype(value["dtype"]).type(self.decode(value["value"]))
        if tag == "float":
            return float(value["value"])
        if tag == "np.ndarray":
            return np.load(io.BytesIO(self.archive.read(value["path"])), allow_pickle=False)
        if tag == "xgboost.XGBClassifier":
            from xgboost import XGBClassifier
            params = self.decode(value["params"])
            model = XGBClassifier(**params)
            model.load_model(bytearray(self.archive.read(value["booster"])))
            model.set_params(**params)  # load_model fills some wrapper params (e.g. base_score); keep the saved ones
            return model
        if tag == "object":
            name = value["class"]
            if name not in _ALLOWED_CLASSES:
                raise ValueError(f"class {name!r} is not allowed in a LAMP model bundle")
            module, _, attr = name.rpartition(".")
            cls = getattr(importlib.import_module(module), attr)
            obj = cls.__new__(cls)
            obj.__dict__.update(self.decode(value["state"]))
            return obj
        raise ValueError(f"malformed LAMP model bundle entry: {str(value)[:80]}")


def _library_versions() -> Dict[str, str]:
    import xgboost

    from lamp import __version__
    return {"lamp": __version__, "xgboost": xgboost.__version__, "numpy": np.__version__}


def validate_model_bundle(bundle: Dict[str, Any]) -> None:
    """Check that ``bundle`` holds a met_model and a set_model with the attributes used at inference."""
    for key in BUNDLE_KEYS:
        if key not in bundle:
            raise ValueError(f"model bundle is missing {key!r}")
        model = bundle[key]
        missing = [attr for attr in REQUIRED_MODEL_ATTRIBUTES if not hasattr(model, attr)]
        if missing:
            raise ValueError(f"{key} is missing required attributes: {', '.join(missing)}")
        if 'optimal_threshold' not in model.performance_primary:
            raise ValueError(f"{key}.performance_primary must contain an optimal_threshold value")


def save_model_bundle(bundle: Dict[str, Any], file_path: Union[str, Path]) -> Path:
    """Write a model bundle (``{"met_model": ..., "set_model": ...}``) in the LAMP bundle format."""
    validate_model_bundle(bundle)
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        encoded = _Writer(archive).encode(bundle)
        manifest = {"format": BUNDLE_FORMAT, "format_version": BUNDLE_FORMAT_VERSION,
                    "written_by": _library_versions(), "bundle": encoded}
        _write(archive, "bundle.json", json.dumps(manifest, indent=1, allow_nan=False).encode())
    logger.info(f"Saved LAMP model bundle to {path}")
    return path


def load_model_bundle(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a LAMP model bundle (.zip)."""
    path = Path(file_path)
    if path.is_dir():
        raise ValueError(f"{path} is a directory, not a LAMP model bundle (.zip)")
    if not path.is_file():
        raise FileNotFoundError(f"model bundle not found: {path}")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"{path} is not a LAMP model bundle (expected a .zip written by LAMP)")
    with zipfile.ZipFile(path) as archive:
        if "bundle.json" not in archive.namelist():
            raise ValueError(f"{path} is not a LAMP model bundle (a zip without bundle.json)")
        manifest = json.loads(archive.read("bundle.json"))
        if manifest.get("format") != BUNDLE_FORMAT or manifest.get("format_version") != BUNDLE_FORMAT_VERSION:
            raise ValueError(f"{path} is not a supported LAMP model bundle "
                             f"(format {manifest.get('format')!r}, version {manifest.get('format_version')!r})")
        return _Reader(archive).decode(manifest["bundle"])


def set_model_threads(model: Any, threads: int) -> None:
    """Make every XGBoost member of a bundle model predict with ``threads`` (results do not depend on it)."""
    classifier = model.model_primary
    for member in getattr(classifier, "members", [classifier]):
        if "n_jobs" in member.get_params():
            member.set_params(n_jobs=threads)
