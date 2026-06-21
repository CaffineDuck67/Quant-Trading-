"""
Global configuration for the Quant Trading Platform.
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List


# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


# ── Data Settings ────────────────────────────────────────────────────────────
@dataclass
class DataConfig:
    date_col: str = "Date"
    open_col: str = "Open"
    high_col: str = "High"
    low_col: str = "Low"
    close_col: str = "Close"
    volume_col: str = "Volume"
    target_col: str = "target"
    test_size: float = 0.2
    random_state: int = 42


# ── Indicator Settings ───────────────────────────────────────────────────────
@dataclass
class IndicatorConfig:
    sma_windows: List[int] = field(default_factory=lambda: [10, 20, 50, 200])
    ema_windows: List[int] = field(default_factory=lambda: [10, 20, 50])
    rsi_window: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_window: int = 20
    bb_std: float = 2.0
    atr_window: int = 14
    adx_window: int = 14
    stoch_k_window: int = 14
    stoch_d_window: int = 3
    vwap_window: int = 20


# ── Feature Engineering Settings ─────────────────────────────────────────────
@dataclass
class FeatureConfig:
    lag_days: List[int] = field(default_factory=lambda: [1, 2, 3, 5, 10])
    rolling_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 60])
    volatility_window: int = 20
    momentum_window: int = 10


# ── Strategy Settings ────────────────────────────────────────────────────────
@dataclass
class StrategyConfig:
    initial_capital: float = 100_000.0
    commission_pct: float = 0.001        # 0.1 % per trade
    slippage_pct: float = 0.0005         # 0.05 %
    position_size_pct: float = 0.95      # use 95 % of available cash
    ma_fast: int = 10
    ma_slow: int = 50
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    bb_entry_std: float = 2.0
    breakout_window: int = 20


# ── ML Settings ──────────────────────────────────────────────────────────────
@dataclass
class MLConfig:
    test_size: float = 0.2
    n_splits: int = 5
    random_state: int = 42
    xgb_params: dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "use_label_encoder": False,
        "random_state": 42,
    })
    lgbm_params: dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "binary",
        "metric": "auc",
        "random_state": 42,
        "verbose": -1,
    })
    rf_params: dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": -1,
    })
    lr_params: dict = field(default_factory=lambda: {
        "C": 1.0,
        "max_iter": 1000,
        "random_state": 42,
    })


# ── Singleton instances ──────────────────────────────────────────────────────
data_cfg = DataConfig()
indicator_cfg = IndicatorConfig()
feature_cfg = FeatureConfig()
strategy_cfg = StrategyConfig()
ml_cfg = MLConfig()
