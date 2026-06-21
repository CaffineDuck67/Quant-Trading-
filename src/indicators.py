"""
Technical indicators module.

All indicators are implemented using pure pandas / numpy to avoid hard
dependencies on TA-Lib.  The public ``TechnicalIndicators`` class applies
every indicator to a DataFrame in one call.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import indicator_cfg
from src.utils import setup_logger

logger = setup_logger(__name__)


class TechnicalIndicators:
    """Apply a suite of technical indicators to an OHLCV DataFrame.

    Parameters
    ----------
    config : IndicatorConfig
        Indicator parameter configuration.
    """

    def __init__(self, config=indicator_cfg) -> None:
        self.cfg = config

    def apply_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply every indicator and return the enriched DataFrame.

        The DataFrame must contain columns: Open, High, Low, Close, Volume.

        Parameters
        ----------
        df : pd.DataFrame
            OHLCV DataFrame with a DatetimeIndex.

        Returns
        -------
        pd.DataFrame
            Original DataFrame with indicator columns appended.
        """
        logger.info("Applying all technical indicators to %d rows", len(df))
        df = df.copy()
        df = self.add_sma(df)
        df = self.add_ema(df)
        df = self.add_rsi(df)
        df = self.add_macd(df)
        df = self.add_bollinger_bands(df)
        df = self.add_atr(df)
        df = self.add_adx(df)
        df = self.add_stochastic(df)
        df = self.add_obv(df)
        df = self.add_vwap(df)
        logger.info("Indicator columns added: %d total columns", len(df.columns))
        return df

    # ── Individual Indicators ────────────────────────────────────────────────

    def add_sma(self, df: pd.DataFrame) -> pd.DataFrame:
        """Simple Moving Average for each window in config."""
        for w in self.cfg.sma_windows:
            df[f"SMA_{w}"] = df["Close"].rolling(window=w).mean()
        return df

    def add_ema(self, df: pd.DataFrame) -> pd.DataFrame:
        """Exponential Moving Average for each window in config."""
        for w in self.cfg.ema_windows:
            df[f"EMA_{w}"] = df["Close"].ewm(span=w, adjust=False).mean()
        return df
