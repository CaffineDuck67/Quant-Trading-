"""
Trading strategies module.

Each strategy inherits from ``BaseStrategy`` and implements ``generate_signals``.
Strategies produce a signal column (1 = buy, -1 = sell, 0 = hold) and a
position-size column used by the backtester.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from src.config import strategy_cfg
from src.utils import setup_logger

logger = setup_logger(__name__)


# ── Trade Log Entry ──────────────────────────────────────────────────────────

@dataclass
class Trade:
    """Single round-trip trade record."""
    entry_date: pd.Timestamp
    exit_date: Optional[pd.Timestamp]
    direction: str          # "long"
    entry_price: float
    exit_price: Optional[float]
    shares: int
    pnl: float = 0.0
    pnl_pct: float = 0.0


# ── Base Strategy ────────────────────────────────────────────────────────────

class BaseStrategy(ABC):
    """Abstract base class for all strategies.

    Parameters
    ----------
    name : str
        Human-readable strategy name.
    config : StrategyConfig
        Strategy parameters.
    """

    def __init__(self, name: str, config=strategy_cfg) -> None:
        self.name = name
        self.cfg = config

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with ``signal`` and ``position_size`` columns.

        Parameters
        ----------
        df : pd.DataFrame
            OHLCV DataFrame (with indicators already applied).

        Returns
        -------
        pd.DataFrame
            Copy of *df* with ``signal`` and ``position_size`` appended.
        """

    def __repr__(self) -> str:
        return f"<Strategy: {self.name}>"


# ── 1. Moving Average Crossover ─────────────────────────────────────────────

class MACrossover(BaseStrategy):
    """Buy when fast MA crosses above slow MA; sell on the opposite cross."""

    def __init__(self, config=strategy_cfg) -> None:
        super().__init__(name="MA Crossover", config=config)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        fast = f"SMA_{self.cfg.ma_fast}"
        slow = f"SMA_{self.cfg.ma_slow}"

        if fast not in df.columns or slow not in df.columns:
            # Fallback: compute on the fly
            df[fast] = df["Close"].rolling(self.cfg.ma_fast).mean()
            df[slow] = df["Close"].rolling(self.cfg.ma_slow).mean()

        df["signal"] = 0
        df.loc[df[fast] > df[slow], "signal"] = 1
        df.loc[df[fast] < df[slow], "signal"] = -1
        df["signal"] = df["signal"].diff().clip(-1, 1).fillna(0).astype(int)
        df["position_size"] = self.cfg.position_size_pct
        logger.info("Signals generated for %s", self.name)
        return df


# ── 2. RSI Reversal ─────────────────────────────────────────────────────────
