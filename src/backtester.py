"""
Backtesting engine.

A reusable, event-driven backtester that iterates over OHLCV bars,
executes signals from a strategy, and delegates position / cash management
to the ``Portfolio`` class.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from src.config import strategy_cfg
from src.portfolio import Portfolio
from src.strategies import BaseStrategy
from src.utils import setup_logger

logger = setup_logger(__name__)


class Backtester:
    

    def __init__(
        self,
        strategy: BaseStrategy,
        data: pd.DataFrame,
        initial_capital: float = strategy_cfg.initial_capital,
        commission_pct: float = strategy_cfg.commission_pct,
        slippage_pct: float = strategy_cfg.slippage_pct,
    ) -> None:
        self.strategy = strategy
        self.data = data.copy()
        self.portfolio = Portfolio(
            initial_capital=initial_capital,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
        )

    def run(self) -> Dict:
        """Execute the backtest bar-by-bar.

        Returns
        -------
        dict
            Dictionary with keys ``equity_curve``, ``trade_log``,
            ``portfolio``, ``data``, and ``strategy_name``.
        """
        logger.info(
            "Running backtest for '%s' on %d bars with $%s capital",
            self.strategy.name, len(self.data), f"{self.portfolio.initial_capital:,.0f}",
        )
        self.portfolio.reset()

        for i, (date, row) in enumerate(self.data.iterrows()):
            signal = row.get("signal", 0)
            price = row["Close"]
            # Fall back to the configured position-size fraction (NOT initial_capital,
            # which Portfolio.buy() treats as a fraction of cash — using the raw
            # capital figure here would try to deploy e.g. 100,000x cash).
            pos_size = row.get("position_size", strategy_cfg.position_size_pct)
            # Clamp defensively in case a custom strategy supplies a bad value.
            pos_size = min(max(float(pos_size), 0.0), 1.0)

            if signal == 1:
                self.portfolio.buy(price, date, position_size_pct=pos_size)
            elif signal == -1:
                self.portfolio.sell(price, date)

            self.portfolio.snapshot(price)

        # Force-close any open position on the last bar
        if self.portfolio.shares > 0:
            last_date = self.data.index[-1]
            last_price = self.data["Close"].iloc[-1]
            self.portfolio.sell(last_price, last_date)
            self.portfolio.snapshot(last_price)

        result = {
            "strategy_name": self.strategy.name,
            "equity_curve": self.portfolio.get_equity_series(index=self.data.index),
            "trade_log": self.portfolio.get_trade_df(),
            "portfolio": self.portfolio,
            "data": self.data,
        }
        n_trades = len(self.portfolio.trade_log)
        final_val = self.portfolio.equity_curve[-1] if self.portfolio.equity_curve else self.portfolio.initial_capital
        logger.info(
            "Backtest complete: %d trades | Final equity: $%s",
            n_trades, f"{final_val:,.2f}",
        )
        return result


class MultiBacktester:
    """Run multiple strategies on the same dataset and compare results.

    Parameters
    ----------
    strategies : list of BaseStrategy
        Strategy instances.
    data : pd.DataFrame
        OHLCV DataFrame (before signals).
    initial_capital : float
        Starting cash per strategy.
    commission_pct : float
        Commission fraction.
    slippage_pct : float
        Slippage fraction.
    """

    def __init__(
        self,
        strategies: List[BaseStrategy],
        data: pd.DataFrame,
        initial_capital: float = strategy_cfg.initial_capital,
        commission_pct: float = strategy_cfg.commission_pct,
        slippage_pct: float = strategy_cfg.slippage_pct,
    ) -> None:
        self.strategies = strategies
        self.data = data
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.results: Dict[str, Dict] = {}

    def run_all(self) -> Dict[str, Dict]:
        """Generate signals and backtest each strategy.

        Returns
        -------
        dict
            Mapping of strategy name → backtest result dict.
        """
        for strat in self.strategies:
            df_with_signals = strat.generate_signals(self.data)
            bt = Backtester(
                strategy=strat,
                data=df_with_signals,
                initial_capital=self.initial_capital,
                commission_pct=self.commission_pct,
                slippage_pct=self.slippage_pct,
            )
            self.results[strat.name] = bt.run()
        return self.results
