"""
Feature engineering pipeline.

Generates lag features, rolling statistics, return features, volatility,
volume, trend, and momentum features used by both the ML models and the
strategy layer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import feature_cfg, data_cfg
from src.utils import setup_logger

logger = setup_logger(__name__)


class FeatureEngineer:
    """Create derived features from an OHLCV + indicators DataFrame.

    Parameters
    ----------
    config : FeatureConfig
        Feature parameter configuration.
    """

    def __init__(self, config=feature_cfg) -> None:
        self.cfg = config

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the full feature-engineering pipeline.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with at least OHLCV columns (and ideally indicators).

        Returns
        -------
        pd.DataFrame
            DataFrame with all engineered features appended.
        """
        logger.info("Starting feature engineering on %d rows", len(df))
        df = df.copy()
        df = self._add_returns(df)
        df = self._add_log_returns(df)
        df = self._add_lag_features(df)
        df = self._add_rolling_statistics(df)
        df = self._add_volatility_features(df)
