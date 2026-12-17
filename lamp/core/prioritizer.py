"""
Score multi-exon (MET) and single-exon (SET) transcripts with the two models of a LAMP model bundle and
combine the results.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from lamp.common.model_io import load_model_bundle, set_model_threads
from lamp.core.pu_prediction import PUModelPredictor

logger = logging.getLogger(__name__)


class TranscriptPrioritizer:
    """
    Wrapper for applying different models to multi-exon and single-exon transcripts
    """
    
    def __init__(self,
                 model_path: str,
                 threads: Optional[int] = None):
        """
        Load the model bundle and create one predictor per transcript type.
        
        Args:
            model_path: Path to the model bundle (.zip)
            threads: Threads for model prediction (default: the count stored in the model bundle)
        """
        logger.info("INITIALIZING TRANSCRIPT TYPE PREDICTOR")
        logger.info("-"*60)
        
        # check model path exist
        model_path = Path(model_path)
        if not model_path.exists():
            logger.error(f"{model_path} does not exist")
            raise FileNotFoundError(f"{model_path} does not exist")
        
        # import pretrained models
        models = load_model_bundle(model_path)
        set_model = models['set_model']
        met_model = models['met_model']
        if threads is not None:
            set_model_threads(met_model, threads)
            set_model_threads(set_model, threads)

        # One predictor per transcript type
        self.met_predictor = PUModelPredictor(met_model)
        self.set_predictor = PUModelPredictor(set_model)

    def run_prioritization(self,
                        multi_exon_features: Dict,
                        single_exon_features: Dict) -> pd.DataFrame:
        """
        Make predictions for each transcript type and combine results
        
        Args:
            multi_exon_features: Feature dictionary for multi-exon transcripts
            single_exon_features: Feature dictionary for single-exon transcripts

        Returns:
            Combined results DataFrame
        """
        logger.info("-"*60)
        logger.info("MAKING PREDICTIONS BY TRANSCRIPT TYPE")
        logger.info("-"*60)

        result_frames = []
        
        # Process multi-exon transcripts
        if multi_exon_features:
            logger.info(f"Processing {len(multi_exon_features)} multi-exon transcripts...")
            met_results = self.met_predictor.predict(multi_exon_features)
            met_results['transcript_type'] = 'multi_exon'
            result_frames.append(met_results)
            logger.info("  Completed multi-exon predictions")
        else:
            logger.info("No multi-exon transcripts to process")
        
        # Process single-exon transcripts
        if single_exon_features:
            logger.info(f"Processing {len(single_exon_features)} single-exon transcripts...")
            set_results = self.set_predictor.predict(single_exon_features)
            set_results['transcript_type'] = 'single_exon'
            result_frames.append(set_results)
            logger.info("  Completed single-exon predictions")
        else:
            logger.info("No single-exon transcripts to process")
        
        # Combine results
        results_df = pd.concat(result_frames, ignore_index=True) if result_frames else pd.DataFrame()
        if results_df.empty:
            logger.warning("No transcripts to process")

        return results_df
