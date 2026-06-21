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

    def add_rsi(self, df: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
        """Relative Strength Index.

        Uses the Wilder smoothing method (equivalent to ``ewm(alpha=1/window)``).
        """
        w = window or self.cfg.rsi_window
        delta = df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / w, min_periods=w, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / w, min_periods=w, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df["RSI"] = 100 - (100 / (1 + rs))
        return df

    def add_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """MACD line, Signal line, and Histogram."""
        fast_ema = df["Close"].ewm(span=self.cfg.macd_fast, adjust=False).mean()
        slow_ema = df["Close"].ewm(span=self.cfg.macd_slow, adjust=False).mean()
        df["MACD"] = fast_ema - slow_ema
        df["MACD_Signal"] = df["MACD"].ewm(span=self.cfg.macd_signal, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
        return df

    def add_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bollinger Bands (upper, middle, lower) and %B."""
        w = self.cfg.bb_window
        s = self.cfg.bb_std
        df["BB_Middle"] = df["Close"].rolling(window=w).mean()
        rolling_std = df["Close"].rolling(window=w).std()
        df["BB_Upper"] = df["BB_Middle"] + s * rolling_std
        df["BB_Lower"] = df["BB_Middle"] - s * rolling_std
        df["BB_PctB"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])
        return df

    def add_atr(self, df: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
        """Average True Range."""
        w = window or self.cfg.atr_window
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift()).abs()
        low_close = (df["Low"] - df["Close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["ATR"] = true_range.ewm(alpha=1 / w, min_periods=w, adjust=False).mean()
        return df

    def add_adx(self, df: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
        """Average Directional Index with +DI and -DI."""
        w = window or self.cfg.adx_window
        high_diff = df["High"].diff()
        low_diff = -df["Low"].diff()

        plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0.0)
        minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0.0)

        atr = df["High"] - df["Low"]
        atr = pd.concat([
            atr,
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs(),
        ], axis=1).max(axis=1)
        atr_smooth = atr.ewm(alpha=1 / w, min_periods=w, adjust=False).mean()

        plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(
            alpha=1 / w, min_periods=w, adjust=False
        ).mean() / atr_smooth
        minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(
            alpha=1 / w, min_periods=w, adjust=False
        ).mean() / atr_smooth

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        df["ADX"] = dx.ewm(alpha=1 / w, min_periods=w, adjust=False).mean()
        df["Plus_DI"] = plus_di
        df["Minus_DI"] = minus_di
        return df

    def add_stochastic(self, df: pd.DataFrame) -> pd.DataFrame:
        """Stochastic Oscillator (%K and %D)."""
        k_w = self.cfg.stoch_k_window
        d_w = self.cfg.stoch_d_window
        low_min = df["Low"].rolling(window=k_w).min()
        high_max = df["High"].rolling(window=k_w).max()
        df["Stoch_K"] = 100 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)
        df["Stoch_D"] = df["Stoch_K"].rolling(window=d_w).mean()
        return df

    def add_obv(self, df: pd.DataFrame) -> pd.DataFrame:
        """On-Balance Volume."""
        direction = np.sign(df["Close"].diff())
        direction.iloc[0] = 0
        df["OBV"] = (direction * df["Volume"]).cumsum()
        return df

    def add_vwap(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume-Weighted Average Price (rolling approximation).

        Uses a rolling window rather than intraday cumulative sum,
        making it suitable for daily data.
        """
        typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
        w = self.cfg.vwap_window
        df["VWAP"] = (typical_price * df["Volume"]).rolling(window=w).sum() / (
            df["Volume"].rolling(window=w).sum().replace(0, np.nan)
        )
        return df
