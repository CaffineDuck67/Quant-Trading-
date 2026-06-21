"""
Utility helpers used across the platform.
"""
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd


def setup_logger(name: str, level: int = logging.INFO, log_file: Optional[Path] = None) -> logging.Logger:
    """Create and return a configured logger.

    Parameters
    ----------
    name : str
        Logger name (usually ``__name__``).
    level : int
        Logging level.
    log_file : Path, optional
        If provided, logs are also written to this file.

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_file))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_ohlcv(df: pd.DataFrame, required_cols: Optional[list] = None) -> pd.DataFrame:
    """Validate that a DataFrame contains the required OHLCV columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    required_cols : list, optional
        Column names to check. Defaults to standard OHLCV.

    Raises
    ------
    ValueError
        If any required column is missing.

    Returns
    -------
    pd.DataFrame
        The validated DataFrame.
    """
    if required_cols is None:
        required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide two numbers safely, returning *default* when denominator is zero."""
    if denominator == 0:
        return default
    return numerator / denominator


def pct_format(value: float) -> str:
    """Return a percentage-formatted string."""
    return f"{value * 100:.2f}%"


def currency_format(value: float, symbol: str = "$") -> str:
    """Return a currency-formatted string."""
    return f"{symbol}{value:,.2f}"
