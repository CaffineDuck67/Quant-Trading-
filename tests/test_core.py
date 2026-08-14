"""
Unit tests for core platform components.

Run:  pytest tests/ -v
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

from src.config import data_cfg, strategy_cfg, indicator_cfg, feature_cfg
from src.indicators import TechnicalIndicators
from src.feature_engineering import FeatureEngineer
from src.strategies import get_strategy, STRATEGY_REGISTRY
from src.backtester import Backtester
from src.portfolio import Portfolio
from src.metrics import (
    total_return, annualized_return, sharpe_ratio, max_drawdown,
    win_rate, profit_factor, compute_all_metrics,
)
from src.utils import safe_divide, pct_format, currency_format, validate_ohlcv


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """Create a minimal OHLCV DataFrame for testing."""
    np.random.seed(42)
    n = 200
    dates = pd.bdate_range("2022-01-03", periods=n)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n)) * 0.5
    low = close - np.abs(np.random.randn(n)) * 0.5
    open_ = low + (high - low) * np.random.uniform(0, 1, n)
    volume = np.random.randint(100_000, 1_000_000, n).astype(float)

    df = pd.DataFrame({
        "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": volume,
    }, index=dates)
    df.index.name = "Date"
    return df


@pytest.fixture
def indicators_df(sample_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """OHLCV with all indicators applied."""
    return TechnicalIndicators().apply_all(sample_ohlcv)


@pytest.fixture
def features_df(indicators_df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV with indicators + engineered features."""
    return FeatureEngineer().build(indicators_df)


# ── Utils Tests ──────────────────────────────────────────────────────────────

class TestUtils:
    def test_safe_divide(self):
        assert safe_divide(10, 2) == 5.0
        assert safe_divide(10, 0) == 0.0
        assert safe_divide(10, 0, default=-1) == -1

    def test_pct_format(self):
        assert pct_format(0.1234) == "12.34%"

    def test_currency_format(self):
        assert currency_format(1234.56) == "$1,234.56"

    def test_validate_ohlcv_valid(self, sample_ohlcv):
        df = sample_ohlcv.reset_index()
        result = validate_ohlcv(df)
        assert result is not None

    def test_validate_ohlcv_missing(self):
        df = pd.DataFrame({"A": [1]})
        with pytest.raises(ValueError, match="Missing required columns"):
            validate_ohlcv(df)


# ── Indicators Tests ─────────────────────────────────────────────────────────

class TestIndicators:
    def test_all_indicators_added(self, indicators_df):
        expected = ["SMA_10", "EMA_10", "RSI", "MACD", "MACD_Signal",
                    "BB_Upper", "BB_Lower", "ATR", "ADX", "Stoch_K", "OBV", "VWAP"]
        for col in expected:
            assert col in indicators_df.columns, f"Missing indicator: {col}"

    def test_rsi_range(self, indicators_df):
        rsi = indicators_df["RSI"].dropna()
        assert rsi.min() >= 0
        assert rsi.max() <= 100

    def test_bollinger_bands_order(self, indicators_df):
        df = indicators_df.dropna(subset=["BB_Upper", "BB_Middle", "BB_Lower"])
        assert (df["BB_Upper"] >= df["BB_Middle"]).all()
        assert (df["BB_Middle"] >= df["BB_Lower"]).all()


# ── Feature Engineering Tests ────────────────────────────────────────────────

class TestFeatureEngineering:
    def test_returns_present(self, features_df):
        assert "Daily_Return" in features_df.columns
        assert "Log_Return" in features_df.columns

    def test_target_present(self, features_df):
        assert "target" in features_df.columns
        assert set(features_df["target"].dropna().unique()).issubset({0, 1})

    def test_lag_features(self, features_df):
        assert "Close_Lag_1" in features_df.columns
        assert "Return_Lag_5" in features_df.columns

    def test_volatility(self, features_df):
        assert "Volatility" in features_df.columns


# ── Strategy Tests ───────────────────────────────────────────────────────────

class TestStrategies:
    def test_registry_has_all(self):
        expected = {"MA Crossover", "RSI Reversal", "Bollinger Mean Reversion",
                    "MACD Trend Following", "Breakout"}
        assert expected == set(STRATEGY_REGISTRY.keys())

    def test_signals_generated(self, indicators_df):
        for name in STRATEGY_REGISTRY:
            strat = get_strategy(name)
            df = strat.generate_signals(indicators_df)
            assert "signal" in df.columns
            assert "position_size" in df.columns
            assert set(df["signal"].unique()).issubset({-1, 0, 1})

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            get_strategy("Nonexistent")


# ── Portfolio Tests ──────────────────────────────────────────────────────────

class TestPortfolio:
    def test_buy_sell_cycle(self):
        port = Portfolio(initial_capital=100_000)
        date = pd.Timestamp("2023-01-01")
        port.buy(100.0, date)
        assert port.shares > 0
        assert port.cash < 100_000

        port.sell(110.0, pd.Timestamp("2023-01-10"))
        assert port.shares == 0
        assert len(port.trade_log) == 1
        assert port.trade_log[0].pnl > 0

    def test_snapshot(self):
        port = Portfolio(initial_capital=50_000)
        port.snapshot(100.0)
        assert len(port.equity_curve) == 1
        assert port.equity_curve[0] == 50_000.0


# ── Backtester Tests ─────────────────────────────────────────────────────────

class TestBacktester:
    def test_backtest_runs(self, indicators_df):
        strat = get_strategy("MA Crossover")
        df_signals = strat.generate_signals(indicators_df)
        bt = Backtester(strat, df_signals)
        result = bt.run()

        assert "equity_curve" in result
        assert "trade_log" in result
        assert len(result["equity_curve"]) >= len(df_signals) - 1

    def test_missing_position_size_does_not_overleverage(self, indicators_df):
        """A strategy that forgets to set 'position_size' must not cause the
        backtester to try to deploy more than 100% of cash (regression test
        for the initial_capital-as-fraction fallback bug)."""
        strat = get_strategy("MA Crossover")
        df_signals = strat.generate_signals(indicators_df)
        df_signals = df_signals.drop(columns=["position_size"])
        bt = Backtester(strat, df_signals)
        result = bt.run()

        # Equity should never go negative — proof the fallback fraction was
        # sane (<=1.0) rather than the raw initial_capital figure, which
        # would have driven cash deeply negative on the first buy.
        assert min(result["equity_curve"]) > -1e-6


# ── Metrics Tests ────────────────────────────────────────────────────────────

class TestMetrics:
    def test_total_return(self):
        equity = pd.Series([100, 110, 120, 115, 130])
        assert abs(total_return(equity) - 0.30) < 1e-6

    def test_max_drawdown(self):
        equity = pd.Series([100, 110, 90, 95, 105])
        mdd = max_drawdown(equity)
        assert mdd < 0

    def test_win_rate(self):
        trades = pd.DataFrame({"pnl": [100, -50, 200, -30, 150]})
        assert win_rate(trades) == 0.6

    def test_compute_all(self):
        equity = pd.Series(np.linspace(100, 150, 252))
        trades = pd.DataFrame({"pnl": [10, -5, 20, -3, 15, 8, -2]})
        metrics = compute_all_metrics(equity, trades)
        assert "Sharpe Ratio" in metrics
        assert "Total Return" in metrics
