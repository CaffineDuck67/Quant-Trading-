"""
Institutional-grade performance metrics.

All functions accept a pandas Series of equity values (or returns) and
return scalar performance statistics.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.utils import safe_divide, setup_logger

logger = setup_logger(__name__)

TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE = 0.04   # annualized


# ── Core Metrics ─────────────────────────────────────────────────────────────

def total_return(equity: pd.Series) -> float:
    """Total return from first to last equity value."""
    return equity.iloc[-1] / equity.iloc[0] - 1


def annualized_return(equity: pd.Series) -> float:
    """Compound Annual Growth Rate (CAGR)."""
    n_days = len(equity)
    n_years = n_days / TRADING_DAYS_PER_YEAR
    if n_years <= 0:
        return 0.0
    total = equity.iloc[-1] / equity.iloc[0]
    return total ** (1 / n_years) - 1


def cagr(equity: pd.Series) -> float:
    """Alias for annualized_return."""
    return annualized_return(equity)


def annualized_volatility(equity: pd.Series) -> float:
    """Annualized standard deviation of daily returns."""
    returns = equity.pct_change().dropna()
    return returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def sharpe_ratio(equity: pd.Series, rf: float = RISK_FREE_RATE) -> float:
    """Annualized Sharpe Ratio."""
    ann_ret = annualized_return(equity)
    ann_vol = annualized_volatility(equity)
    return safe_divide(ann_ret - rf, ann_vol)


def sortino_ratio(equity: pd.Series, rf: float = RISK_FREE_RATE) -> float:
    """Sortino Ratio (downside deviation only)."""
    returns = equity.pct_change().dropna()
    ann_ret = annualized_return(equity)
    downside = returns[returns < 0]
    downside_dev = downside.std() * np.sqrt(TRADING_DAYS_PER_YEAR) if len(downside) > 0 else 1e-9
    return safe_divide(ann_ret - rf, downside_dev)


def calmar_ratio(equity: pd.Series) -> float:
    """Calmar Ratio = CAGR / Max Drawdown."""
    mdd = max_drawdown(equity)
    return safe_divide(annualized_return(equity), abs(mdd))


def max_drawdown(equity: pd.Series) -> float:
    """Maximum Drawdown (negative value)."""
    cummax = equity.cummax()
    drawdown = (equity - cummax) / cummax
    return drawdown.min()


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Full drawdown time series."""
    cummax = equity.cummax()
    return (equity - cummax) / cummax


def profit_factor(trade_df: pd.DataFrame) -> float:
    """Gross profit / gross loss."""
    if trade_df.empty:
        return 0.0
    gross_profit = trade_df.loc[trade_df["pnl"] > 0, "pnl"].sum()
    gross_loss = abs(trade_df.loc[trade_df["pnl"] < 0, "pnl"].sum())
    return safe_divide(gross_profit, gross_loss, default=float("inf"))


def win_rate(trade_df: pd.DataFrame) -> float:
    """Fraction of winning trades."""
    if trade_df.empty:
        return 0.0
    wins = (trade_df["pnl"] > 0).sum()
    return wins / len(trade_df)


def avg_trade_return(trade_df: pd.DataFrame) -> float:
    """Mean PnL per trade."""
    if trade_df.empty:
        return 0.0
    return trade_df["pnl"].mean()


def risk_reward_ratio(trade_df: pd.DataFrame) -> float:
    """Average win / average loss (absolute)."""
    if trade_df.empty:
        return 0.0
    avg_win = trade_df.loc[trade_df["pnl"] > 0, "pnl"].mean()
    avg_loss = abs(trade_df.loc[trade_df["pnl"] < 0, "pnl"].mean())
    return safe_divide(avg_win, avg_loss)


def alpha(equity: pd.Series, benchmark: pd.Series, rf: float = RISK_FREE_RATE) -> float:
    """Jensen's Alpha (annualized)."""
    port_ret = annualized_return(equity)
    bench_ret = annualized_return(benchmark)
    b = beta(equity, benchmark)
    return port_ret - (rf + b * (bench_ret - rf))


def beta(equity: pd.Series, benchmark: pd.Series) -> float:
    """Portfolio beta relative to benchmark."""
    port_ret = equity.pct_change().dropna()
    bench_ret = benchmark.pct_change().dropna()
    aligned = pd.concat([port_ret, bench_ret], axis=1).dropna()
    if aligned.empty:
        return 0.0
    cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])
    return safe_divide(cov[0, 1], cov[1, 1])


def information_ratio(equity: pd.Series, benchmark: pd.Series) -> float:
    """Information Ratio = active return / tracking error."""
    port_ret = equity.pct_change().dropna()
    bench_ret = benchmark.pct_change().dropna()
    aligned = pd.concat([port_ret, bench_ret], axis=1).dropna()
    if aligned.empty:
        return 0.0
    active_return = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    tracking_error = active_return.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    ann_active = active_return.mean() * TRADING_DAYS_PER_YEAR
    return safe_divide(ann_active, tracking_error)


# ── Summary Report ───────────────────────────────────────────────────────────

def compute_all_metrics(
    equity: pd.Series,
    trade_df: pd.DataFrame,
    benchmark: pd.Series | None = None,
) -> Dict[str, float]:
    """Compute every metric and return a flat dictionary.

    Parameters
    ----------
    equity : pd.Series
        Strategy equity curve.
    trade_df : pd.DataFrame
        Trade log from portfolio.
    benchmark : pd.Series, optional
        Benchmark equity curve (for alpha, beta, IR).

    Returns
    -------
    dict
        Metric name → value.
    """
    metrics: Dict[str, float] = {
        "Total Return": total_return(equity),
        "Annualized Return": annualized_return(equity),
        "CAGR": cagr(equity),
        "Volatility": annualized_volatility(equity),
        "Sharpe Ratio": sharpe_ratio(equity),
        "Sortino Ratio": sortino_ratio(equity),
        "Calmar Ratio": calmar_ratio(equity),
        "Max Drawdown": max_drawdown(equity),
        "Profit Factor": profit_factor(trade_df),
        "Win Rate": win_rate(trade_df),
        "Avg Trade Return": avg_trade_return(trade_df),
        "Risk/Reward Ratio": risk_reward_ratio(trade_df),
        "Total Trades": len(trade_df),
    }
    if benchmark is not None:
        metrics["Alpha"] = alpha(equity, benchmark)
        metrics["Beta"] = beta(equity, benchmark)
        metrics["Information Ratio"] = information_ratio(equity, benchmark)

    logger.info("Computed %d metrics", len(metrics))
    return metrics
