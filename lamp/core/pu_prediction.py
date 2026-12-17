"""Score transcript feature records with one model of a LAMP model bundle."""

import logging
from dataclasses import fields, is_dataclass
from functools import partial
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)

SUPPORT_COLUMNS = ('length', 'total_reads', 'num_samples_with_reads', 'unique_map_ratio')


def _attribute(obj, name, default=0):
    return getattr(obj, name, default)


class PUModelPredictor:
    """Score transcript feature records with one model of a bundle."""
    
    def __init__(self, model: object):
        """
        Initialize the predictor.

        Args:
            model: bundle model (BaggedPUModel)
        """
        self.classifier = model.model_primary
        self.scaler = model.scaler_primary
        self.feature_names = model.feature_names_primary
        logger.info(f"Loaded model with {len(self.feature_names)} features")

    def prepare_features(self,
                        features_dict: Dict,
                        target_features: list) -> pd.DataFrame:
        """
        Prepare feature matrix from raw features, selecting only target features
        
        Args:
            features_dict: Dictionary of transcript features
            target_features: List of feature names to select for this model
        
        Returns:
            features_df: Prepared features DataFrame with only target features
        """
        transcript_ids = list(features_dict.keys())
        if not target_features:
            return pd.DataFrame(index=transcript_ids)

        records = []
        ignored_features = {'transcript_id', 'samples_with_support'}

        for features in features_dict.values():
            if isinstance(features, dict):
                getter = features.get
                available = set(features)
            else:
                available = ({field.name for field in fields(features)} if is_dataclass(features)
                             else set(vars(features)))
                getter = partial(_attribute, features)

            records.append({
                feature_name: getter(feature_name, 0)
                if feature_name in available and feature_name not in ignored_features
                else 0
                for feature_name in target_features
            })

        return pd.DataFrame.from_records(
            records,
            index=transcript_ids,
            columns=target_features
        ).fillna(0)
    
    def predict(self, features_dict: Dict) -> pd.DataFrame:
        """
        Score every transcript.

        Args:
            features_dict: Dictionary of transcript features

        Returns:
            DataFrame with transcript_id, confidence_score, model_used and the support columns present
        """
        logger.info("Scoring transcripts...")
        transcript_ids = list(features_dict.keys())
        features_df = self.prepare_features(features_dict, self.feature_names)
        predictions = self.classifier.predict_proba(self.scaler.transform(features_df.values))[:, 1]
        logger.info(f"  Scored {len(transcript_ids)} transcripts")

        results_df = pd.DataFrame({
            'transcript_id': transcript_ids,
            'confidence_score': predictions,
            'model_used': ['primary'] * len(transcript_ids),
        })

        # Report raw support columns for inspection and post-filtering (the model itself uses
        # sample-normalised support features)
        support_df = self.prepare_features(features_dict, list(SUPPORT_COLUMNS))
        for col in SUPPORT_COLUMNS:
            if self._has_feature(features_dict, col):
                results_df[col] = support_df[col].values

        return results_df

    @staticmethod
    def _has_feature(features_dict: Dict, name: str) -> bool:
        """Whether the (first) feature record carries ``name``."""
        if not features_dict:
            return False
        record = next(iter(features_dict.values()))
        if isinstance(record, dict):
            return name in record
        if is_dataclass(record):
            return name in {f.name for f in fields(record)}
        return hasattr(record, name)
