"""
Portfolio tracking module.

Manages cash, positions, equity curve, and trade logs during a backtest.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from src.utils import setup_logger, safe_divide

logger = setup_logger(__name__)


@dataclass
class TradeRecord:
    """Record of a single completed round-trip trade."""
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: int
    pnl: float
    pnl_pct: float
    direction: str = "long"


class Portfolio:
    """Simulated portfolio used by the backtester.

    Parameters
    ----------
    initial_capital : float
        Starting cash balance.
    commission_pct : float
        Commission as a fraction of trade value.
    slippage_pct : float
        Slippage as a fraction of trade value.
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005,
    ) -> None:
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

        # State
        self.cash: float = initial_capital
        self.shares: int = 0
        self.entry_price: float = 0.0
        self.entry_date: pd.Timestamp | None = None

        # History
        self.equity_curve: List[float] = []
        self.trade_log: List[TradeRecord] = []
        self.positions: List[int] = []      # shares held at each bar

    # ── Trading Actions ──────────────────────────────────────────────────────

    def buy(self, price: float, date: pd.Timestamp, position_size_pct: float = 0.95) -> None:
        """Open a long position.

        Parameters
        ----------
        price : float
            Execution price.
        date : pd.Timestamp
            Date of execution.
        position_size_pct : float
            Fraction of cash to deploy.
        """
        if self.shares > 0:
            return  # already in position
        effective_price = price * (1 + self.slippage_pct)
        investable = self.cash * position_size_pct
        self.shares = int(investable / effective_price)
        cost = self.shares * effective_price
        commission = cost * self.commission_pct
        self.cash -= cost + commission
        self.entry_price = effective_price
        self.entry_date = date
        logger.debug("BUY  %d shares @ %.2f on %s", self.shares, effective_price, date)

    def sell(self, price: float, date: pd.Timestamp) -> None:
        """Close the current long position.

        Parameters
        ----------
        price : float
            Execution price.
        date : pd.Timestamp
            Date of execution.
        """
        if self.shares == 0:
            return  # nothing to sell
        effective_price = price * (1 - self.slippage_pct)
        proceeds = self.shares * effective_price
        commission = proceeds * self.commission_pct
        self.cash += proceeds - commission

        pnl = (effective_price - self.entry_price) * self.shares
        pnl_pct = safe_divide(effective_price - self.entry_price, self.entry_price)

        self.trade_log.append(TradeRecord(
            entry_date=self.entry_date,
            exit_date=date,
            entry_price=self.entry_price,
            exit_price=effective_price,
            shares=self.shares,
            pnl=pnl,
            pnl_pct=pnl_pct,
        ))
        logger.debug("SELL %d shares @ %.2f on %s | PnL: %.2f", self.shares, effective_price, date, pnl)
        self.shares = 0
        self.entry_price = 0.0
        self.entry_date = None

    # ── Snapshot ─────────────────────────────────────────────────────────────

    def snapshot(self, current_price: float) -> float:
        """Record current equity and position, returning total portfolio value.

        Parameters
        ----------
        current_price : float
            Latest closing price.

        Returns
        -------
        float
            Total portfolio value (cash + position mark-to-market).
        """
        equity = self.cash + self.shares * current_price
        self.equity_curve.append(equity)
        self.positions.append(self.shares)
        return equity

    # ── Results ──────────────────────────────────────────────────────────────

    def get_trade_df(self) -> pd.DataFrame:
        """Return the trade log as a DataFrame."""
        if not self.trade_log:
            return pd.DataFrame(columns=[
                "entry_date", "exit_date", "entry_price", "exit_price",
                "shares", "pnl", "pnl_pct", "direction",
            ])
        return pd.DataFrame([t.__dict__ for t in self.trade_log])

    def get_equity_series(self, index: pd.Index | None = None) -> pd.Series:
        """Return the equity curve as a pandas Series.

        Parameters
        ----------
        index : pd.Index, optional
            DatetimeIndex to assign. Defaults to a RangeIndex.
        """
        if index is not None and len(index) == len(self.equity_curve):
            return pd.Series(self.equity_curve, index=index, name="Equity")
        return pd.Series(self.equity_curve, name="Equity")

    def reset(self) -> None:
        """Reset all state for a fresh backtest."""
        self.cash = self.initial_capital
        self.shares = 0
        self.entry_price = 0.0
        self.entry_date = None
        self.equity_curve.clear()
        self.trade_log.clear()
        self.positions.clear()
