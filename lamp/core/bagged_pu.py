"""
Bagged PU model (LAMP model v2).

Mordelet & Vert bagging PU learning: each bag trains a classifier on all labelled positives against an
equal-size random draw of unlabeled candidates, and the score is the mean bag probability. No
reliable-negative mining.

``BaggedPUModel`` holds what inference needs: ``model_primary`` (the bagged classifier), ``scaler_primary``
(identity), ``feature_names_primary`` and ``performance_primary`` (the decision cutoff), as read by
``PUModelPredictor`` and ``PostFilter``.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb

logger = logging.getLogger(__name__)

MODEL_VERSION = "2"
DEFAULT_XGB_PARAMS = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
                          objective="binary:logistic", tree_method="hist", verbosity=0)


def validate_cutoff(name: str, value: float) -> float:
    """Decision cutoffs must lie strictly inside (0, 1); 0 or 1 silently keep everything or nothing."""
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be within (0, 1), got {value}")
    return float(value)


class BaggedClassifier:
    """Average of member classifiers' positive-class probabilities (sklearn-like predict_proba)."""

    def __init__(self, members: Sequence[Any]):
        if not members:
            raise ValueError("BaggedClassifier needs at least one member")
        self.members = list(members)

    def predict_proba(self, X) -> np.ndarray:
        positive = np.mean([np.asarray(m.predict_proba(X))[:, 1] for m in self.members], axis=0)
        return np.column_stack([1.0 - positive, positive])

    @property
    def feature_importances_(self) -> np.ndarray:
        return np.mean([np.asarray(m.feature_importances_) for m in self.members], axis=0)


class IdentityScaler:
    """Tree ensembles need no scaling; keeps the scaler_primary contract."""

    def transform(self, X) -> np.ndarray:
        return np.asarray(X, dtype=float)


class BaggedPUModel:
    """A BaggedClassifier with its feature order and decision cutoff."""

    def __init__(self, classifier: BaggedClassifier, feature_names: List[str], cutoff: float,
                 metadata: Optional[Dict[str, Any]] = None, n_pos: int = 0, n_unlabeled: int = 0):
        validate_cutoff("cutoff", cutoff)
        self.model_version = MODEL_VERSION
        self.model_primary = classifier
        self.scaler_primary = IdentityScaler()
        self.feature_names_primary = list(feature_names)
        self.training_metadata = dict(metadata or {})
        performance = {"optimal_threshold": float(cutoff), "n_train_pos": int(n_pos),
                       "n_train_unlabeled_per_bag": int(n_unlabeled),
                       "threshold_source": self.training_metadata.get("threshold_source", "unspecified")}
        self.performance_primary = dict(performance)

    @property
    def cutoff(self) -> float:
        return self.performance_primary["optimal_threshold"]


def train_bagged_pu(features: pd.DataFrame, labels: Sequence[bool], feature_names: List[str],
                    n_bags: int = 25, unlabeled_multiplier: float = 1.0, cutoff: float = 0.5,
                    seed: int = 42, n_jobs: int = -1, xgb_params: Optional[Dict] = None,
                    metadata: Optional[Dict[str, Any]] = None) -> BaggedPUModel:
    """
    Train a bagged PU model.

    Args:
        features: candidate x feature frame (missing values are filled with 0)
        labels: True for labelled positives, False for unlabeled candidates
        feature_names: columns to use, in model order
        n_bags: number of bags
        unlabeled_multiplier: unlabeled draw size per bag relative to the number of positives
        cutoff: decision cutoff stored in the model and applied by PostFilter
        seed: base random seed (bag b uses seed + b)
        n_jobs: XGBoost threads per bag
        xgb_params: overrides of DEFAULT_XGB_PARAMS
        metadata: extra entries for training_metadata
    """
    labels = np.asarray(labels, dtype=bool)
    if len(labels) != len(features):
        raise ValueError("labels and features differ in length")
    pos, unl = np.flatnonzero(labels), np.flatnonzero(~labels)
    if len(pos) < 2 or len(unl) < 1:
        raise ValueError(f"Need >=2 positives and >=1 unlabeled candidate (got {len(pos)}, {len(unl)})")
    X = features.reindex(columns=feature_names).fillna(0).to_numpy(dtype=float)
    n_draw = min(len(unl), int(round(unlabeled_multiplier * len(pos))))
    params = {**DEFAULT_XGB_PARAMS, **(xgb_params or {}), "n_jobs": n_jobs}
    rng = np.random.default_rng(seed)
    members = []
    for b in range(n_bags):
        draw = rng.choice(unl, size=n_draw, replace=False)
        idx = np.concatenate([pos, draw])
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(draw))])
        model = xgb.XGBClassifier(random_state=seed + b, **params)
        model.fit(X[idx], y)
        members.append(model)
        logger.info(f"Trained bag {b + 1}/{n_bags} ({len(pos)} positives, {n_draw} unlabeled)")
    info = {"method": "bagging_pu", "n_bags": n_bags, "unlabeled_multiplier": unlabeled_multiplier,
            "seed": seed, "xgb_params": params, **(metadata or {})}
    return BaggedPUModel(BaggedClassifier(members), feature_names, cutoff, info, len(pos), n_draw)
