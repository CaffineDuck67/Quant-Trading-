"""
Data loading and preprocessing pipeline.

Handles CSV ingestion, validation, cleaning, and persistence.
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import data_cfg, RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.utils import setup_logger, validate_ohlcv, ensure_dir

logger = setup_logger(__name__)


class DataLoader:
    """Robust CSV data loader with validation and cleaning.

    Parameters
    ----------
    file_path : str or Path
        Path to the CSV file.
    config : DataConfig, optional
        Data configuration instance.
    """

    def __init__(self, file_path: str | Path, config=data_cfg) -> None:
        self.file_path = Path(file_path)
        self.cfg = config
        self._df: Optional[pd.DataFrame] = None

    # ── Public API ───────────────────────────────────────────────────────────

    def load(self) -> pd.DataFrame:
        """Load, validate, and clean the dataset.

        Returns
        -------
        pd.DataFrame
            Cleaned OHLCV DataFrame indexed by date.
        """
        logger.info("Loading data from %s", self.file_path)
        df = pd.read_csv(self.file_path, parse_dates=[self.cfg.date_col])
        df = self._clean(df)
        validate_ohlcv(df)
        df = df.set_index(self.cfg.date_col).sort_index()
        self._df = df
        logger.info("Loaded %d rows × %d columns", len(df), len(df.columns))
        return df

    def save_processed(self, filename: str = "processed_data.csv") -> Path:
        """Persist the cleaned DataFrame to the processed data directory.

        Parameters
        ----------
        filename : str
            Output file name.

        Returns
        -------
        Path
            Path to the saved file.
        """
        if self._df is None:
            raise RuntimeError("Call .load() before saving.")
        out_dir = ensure_dir(PROCESSED_DATA_DIR)
        out_path = out_dir / filename
        self._df.to_csv(out_path)
        logger.info("Saved processed data to %s", out_path)
        return out_path

    @staticmethod
    def load_processed(filename: str = "processed_data.csv") -> pd.DataFrame:
        """Load a previously saved processed dataset.

        Parameters
        ----------
        filename : str
            File name inside the processed data directory.

        Returns
        -------
        pd.DataFrame
        """
        path = PROCESSED_DATA_DIR / filename
        logger.info("Loading processed data from %s", path)
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df

    # ── Private Helpers ──────────────────────────────────────────────────────

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the full cleaning pipeline."""
        initial_len = len(df)

        # 1. Remove exact duplicate rows
        df = df.drop_duplicates()
        logger.info("Removed %d duplicate rows", initial_len - len(df))

        # 2. Drop rows where all OHLCV are NaN
        ohlcv_cols = [self.cfg.open_col, self.cfg.high_col, self.cfg.low_col,
                      self.cfg.close_col, self.cfg.volume_col]
        df = df.dropna(subset=ohlcv_cols, how="all")

        # 3. Forward-fill then back-fill remaining NaN values
        df[ohlcv_cols] = df[ohlcv_cols].ffill().bfill()

        # 4. Cap outliers using IQR on returns
        df = self._cap_outliers(df, self.cfg.close_col)

        # 5. Ensure numeric types
        for col in ohlcv_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # 6. Drop any remaining NaN rows after coercion
        df = df.dropna(subset=ohlcv_cols)

        logger.info("Cleaning complete: %d to %d rows", initial_len, len(df))
        return df.reset_index(drop=True)

    @staticmethod
    def _cap_outliers(df: pd.DataFrame, col: str, factor: float = 3.0) -> pd.DataFrame:
        """Cap extreme values using the IQR method on daily returns.

        Parameters
        ----------
        df : pd.DataFrame
        col : str
            Column to compute returns from.
        factor : float
            IQR multiplier for the whiskers.

        Returns
        -------
        pd.DataFrame
        """
        returns = df[col].pct_change()
        q1, q3 = returns.quantile(0.25), returns.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        outlier_mask = (returns < lower) | (returns > upper)
        n_outliers = outlier_mask.sum()
        if n_outliers > 0:
            logger.info("Capping %d outlier returns in column '%s'", n_outliers, col)
            capped_returns = returns.clip(lower=lower, upper=upper)
            # Reconstruct prices from capped returns
            df.loc[outlier_mask, col] = df[col].shift(1) * (1 + capped_returns)
        return df
