"""
Generate realistic synthetic OHLCV sample data for testing.

Run:  python scripts/generate_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import RAW_DATA_DIR
from src.utils import ensure_dir, setup_logger

logger = setup_logger(__name__)


def generate_ohlcv(
    ticker: str = "SAMPLE",
    start_date: str = "2018-01-02",
    n_days: int = 1500,
    initial_price: float = 100.0,
    annual_return: float = 0.08,
    annual_vol: float = 0.20,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic daily OHLCV data using Geometric Brownian Motion.

    Parameters
    ----------
    ticker : str
        Ticker symbol (for metadata).
    start_date : str
        First trading day.
    n_days : int
        Number of trading days.
    initial_price : float
        Starting price.
    annual_return : float
        Annualized drift.
    annual_vol : float
        Annualized volatility.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        OHLCV DataFrame.
    """
    np.random.seed(seed)
    dt = 1 / 252
    mu = annual_return
    sigma = annual_vol

    dates = pd.bdate_range(start=start_date, periods=n_days)

    # Generate close prices via GBM
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * np.random.randn(n_days)
    log_prices = np.log(initial_price) + np.cumsum(log_returns)
    close = np.exp(log_prices)

    # Generate OHLV from close
    daily_range = sigma * np.sqrt(dt) * np.abs(np.random.randn(n_days)) * close
    high = close + daily_range * np.random.uniform(0.3, 0.7, size=n_days)
    low = close - daily_range * np.random.uniform(0.3, 0.7, size=n_days)
    open_prices = low + (high - low) * np.random.uniform(0.2, 0.8, size=n_days)

    # Volume with trend correlation
    base_volume = 1_000_000
    volume = base_volume * (1 + 0.5 * np.abs(np.random.randn(n_days)))
    volume = volume.astype(int)

    df = pd.DataFrame({
        "Date": dates,
        "Open": np.round(open_prices, 2),
        "High": np.round(high, 2),
        "Low": np.round(low, 2),
        "Close": np.round(close, 2),
        "Volume": volume,
    })

    # Inject a few NaN values for realism
    nan_indices = np.random.choice(range(10, n_days - 10), size=5, replace=False)
    df.loc[nan_indices, "Volume"] = np.nan

    logger.info("Generated %d rows of synthetic OHLCV data for %s", len(df), ticker)
    return df


def main() -> None:
    """Generate and save sample data."""
    out_dir = ensure_dir(RAW_DATA_DIR)
    df = generate_ohlcv()
    out_path = out_dir / "sample_data.csv"
    df.to_csv(out_path, index=False)
    logger.info("Saved sample data to %s", out_path)
    print(f"\nSample data saved to: {out_path}")
    print(f"   Rows: {len(df)}, Date range: {df['Date'].iloc[0]} to {df['Date'].iloc[-1]}")


if __name__ == "__main__":
    main()
