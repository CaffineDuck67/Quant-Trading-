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
        df = self._add_volume_features(df)
        df = self._add_trend_features(df)
        df = self._add_momentum_features(df)
        df = self._add_target(df)
        logger.info("Feature engineering complete: %d columns", len(df.columns))
        return df

    # ── Returns ──────────────────────────────────────────────────────────────

    @staticmethod
    def _add_returns(df: pd.DataFrame) -> pd.DataFrame:
        """Daily percentage returns."""
        df["Daily_Return"] = df["Close"].pct_change()
        return df

    @staticmethod
    def _add_log_returns(df: pd.DataFrame) -> pd.DataFrame:
        """Logarithmic returns."""
        df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
        return df

    # ── Lag Features ─────────────────────────────────────────────────────────

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lag the Close price and returns."""
        for lag in self.cfg.lag_days:
            df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)
            df[f"Return_Lag_{lag}"] = df["Daily_Return"].shift(lag)
        return df

    # ── Rolling Statistics ───────────────────────────────────────────────────

    def _add_rolling_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rolling mean, std, min, max, skew, kurtosis of returns."""
        for w in self.cfg.rolling_windows:
            roll = df["Daily_Return"].rolling(window=w)
            df[f"Roll_Mean_{w}"] = roll.mean()
            df[f"Roll_Std_{w}"] = roll.std()
            df[f"Roll_Min_{w}"] = roll.min()
            df[f"Roll_Max_{w}"] = roll.max()
            df[f"Roll_Skew_{w}"] = roll.skew()
            df[f"Roll_Kurt_{w}"] = roll.kurt()
        return df

    # ── Volatility ───────────────────────────────────────────────────────────

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Historical volatility and Parkinson volatility estimator."""
        w = self.cfg.volatility_window
        df["Volatility"] = df["Daily_Return"].rolling(window=w).std() * np.sqrt(252)
        # Parkinson volatility (uses High and Low)
        df["Parkinson_Vol"] = np.sqrt(
            (np.log(df["High"] / df["Low"]) ** 2).rolling(window=w).mean() / (4 * np.log(2))
        )
        return df

    # ── Volume Features ──────────────────────────────────────────────────────

    @staticmethod
    def _add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
        """Volume change, volume SMA ratio, and relative volume."""
        df["Volume_Change"] = df["Volume"].pct_change()
        df["Volume_SMA_20"] = df["Volume"].rolling(20).mean()
        df["Rel_Volume"] = df["Volume"] / df["Volume_SMA_20"].replace(0, np.nan)
        return df

    # ── Trend Features ───────────────────────────────────────────────────────

    @staticmethod
    def _add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
        """Price position relative to moving averages and high/low range."""
        if "SMA_50" in df.columns:
            df["Price_vs_SMA50"] = df["Close"] / df["SMA_50"] - 1
        if "SMA_200" in df.columns:
            df["Price_vs_SMA200"] = df["Close"] / df["SMA_200"] - 1
        df["High_Low_Ratio"] = df["High"] / df["Low"].replace(0, np.nan) - 1
        df["Close_Open_Ratio"] = df["Close"] / df["Open"].replace(0, np.nan) - 1
        return df

    # ── Momentum Features ────────────────────────────────────────────────────

    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rate of change, Williams %R, and momentum divergence."""
        w = self.cfg.momentum_window
        df["ROC"] = df["Close"].pct_change(periods=w) * 100
        # Williams %R
        high_max = df["High"].rolling(window=w).max()
        low_min = df["Low"].rolling(window=w).min()
        df["Williams_R"] = -100 * (high_max - df["Close"]) / (high_max - low_min).replace(0, np.nan)
        # Price momentum (normalized)
        df["Momentum"] = df["Close"] / df["Close"].shift(w) - 1
        return df

    # ── Target ───────────────────────────────────────────────────────────────

    @staticmethod
    def _add_target(df: pd.DataFrame) -> pd.DataFrame:
        """Binary target: 1 if next-day return is positive, 0 otherwise."""
        df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
        return df
