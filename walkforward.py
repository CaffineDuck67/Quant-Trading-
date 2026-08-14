"""Walk-forward validation utilities for time-ordered financial data.

The splitter never shuffles observations. Each fold contains a training window,
an optional embargo/gap, and a strictly later test window. The optional
``expanding`` mode grows the training window; otherwise it uses a rolling
fixed-size training window.

Example
-------
>>> splitter = WalkForwardSplitter(min_train_size=252, test_size=63,
...                                step_size=63, gap=1)
>>> for train_idx, test_idx in splitter.split(df):
...     train = df.iloc[train_idx]
...     test = df.iloc[test_idx]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardSplit:
    """Metadata and positional indices for one walk-forward fold."""

    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    train_indices: np.ndarray
    test_indices: np.ndarray

    @property
    def train_size(self) -> int:
        return self.train_end - self.train_start

    @property
    def test_size(self) -> int:
        return self.test_end - self.test_start

    @property
    def gap_size(self) -> int:
        return self.test_start - self.train_end


class WalkForwardSplitter:
    """Generate chronological train/test windows for time-series data.

    Parameters are expressed in rows, not calendar days. This is deliberate:
    it makes the split deterministic even when a data set contains holidays or
    missing sessions. Validate and sort the input data before splitting it.

    Parameters
    ----------
    min_train_size:
        Minimum number of observations available for the first training fold.
    test_size:
        Number of observations in every test fold.
    step_size:
        Number of rows by which the next test window advances. Defaults to
        ``test_size`` (non-overlapping test windows).
    gap:
        Number of observations omitted between train and test. Use this as an
        embargo when labels or features have a forward-looking horizon.
    expanding:
        If ``True``, training starts at row zero and expands. If ``False``,
        the training window remains fixed at ``min_train_size`` rows.
    max_train_size:
        Optional cap for expanding windows. When set, only the most recent
        ``max_train_size`` observations are used for training.
    """

    def __init__(
        self,
        min_train_size: int,
        test_size: int,
        step_size: int | None = None,
        gap: int = 0,
        expanding: bool = True,
        max_train_size: int | None = None,
    ) -> None:
        self.min_train_size = self._validate_positive("min_train_size", min_train_size)
        self.test_size = self._validate_positive("test_size", test_size)
        self.step_size = self.test_size if step_size is None else self._validate_positive("step_size", step_size)
        self.gap = self._validate_non_negative("gap", gap)
        self.expanding = bool(expanding)
        if max_train_size is not None:
            max_train_size = self._validate_positive("max_train_size", max_train_size)
            if max_train_size < self.min_train_size:
                raise ValueError("max_train_size must be >= min_train_size")
        self.max_train_size = max_train_size

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(min_train_size={self.min_train_size}, "
            f"test_size={self.test_size}, step_size={self.step_size}, "
            f"gap={self.gap}, expanding={self.expanding}, "
            f"max_train_size={self.max_train_size})"
        )

    @staticmethod
    def _validate_positive(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return int(value)

    @staticmethod
    def _validate_non_negative(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return int(value)

    @staticmethod
    def _validate_n_samples(n_samples: int) -> int:
        if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)) or n_samples < 0:
            raise ValueError("n_samples must be a non-negative integer")
        return int(n_samples)

    def get_n_splits(self, n_samples: int) -> int:
        """Return the number of complete folds available for ``n_samples``."""
        n_samples = self._validate_n_samples(n_samples)
        first_test_start = self.min_train_size + self.gap
        if n_samples < first_test_start + self.test_size:
            return 0
        return 1 + (n_samples - first_test_start - self.test_size) // self.step_size

    def split_indices(self, n_samples: int) -> Iterator[WalkForwardSplit]:
        """Yield validated positional indices and fold boundaries."""
        n_samples = self._validate_n_samples(n_samples)
        if self.get_n_splits(n_samples) == 0:
            warnings.warn(
                f"n_samples={n_samples} is too small to produce any fold with "
                f"{self!r}; split() will yield nothing. This usually indicates "
                "a misconfigured min_train_size/gap/test_size rather than "
                "intentional behavior.",
                RuntimeWarning,
                stacklevel=2,
            )

        fold = 0
        test_start = self.min_train_size + self.gap

        while test_start + self.test_size <= n_samples:
            train_end = test_start - self.gap
            if self.expanding:
                train_start = 0
            else:
                train_start = train_end - self.min_train_size

            if self.max_train_size is not None:
                train_start = max(train_start, train_end - self.max_train_size)

            train_indices = np.arange(train_start, train_end, dtype=int)
            test_end = test_start + self.test_size
            test_indices = np.arange(test_start, test_end, dtype=int)

            if len(train_indices) < self.min_train_size:
                raise RuntimeError("Internal error: generated a training fold below min_train_size")

            yield WalkForwardSplit(
                fold=fold,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                train_indices=train_indices,
                test_indices=test_indices,
            )
            fold += 1
            test_start += self.step_size

    def split(self, data: pd.DataFrame | pd.Series | Sequence[Any]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_indices, test_indices)`` like scikit-learn splitters."""
        n_samples = len(data)
        for fold in self.split_indices(n_samples):
            yield fold.train_indices, fold.test_indices

    def split_frames(self, data: pd.DataFrame | pd.Series) -> Iterator[WalkForwardSplit]:
        """Yield fold metadata while validating time-index ordering.

        The index must be monotonic increasing and unique. These checks prevent
        silent temporal errors before a model is trained.
        """
        if not isinstance(data, (pd.DataFrame, pd.Series)):
            raise TypeError("data must be a pandas DataFrame or Series")
        if not data.index.is_monotonic_increasing:
            raise ValueError("data index must be sorted in increasing chronological order")
        if not data.index.is_unique:
            raise ValueError("data index must be unique")
        yield from self.split_indices(len(data))


def walk_forward_evaluate(
    data: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    estimator_factory: Callable[[], Any],
    scorer: Callable[[pd.Series, Any], float],
    splitter: WalkForwardSplitter,
    fit_kwargs: Mapping[str, Any] | None = None,
    predictor: Callable[[Any, pd.DataFrame], Any] | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Fit and evaluate a fresh estimator on every chronological fold.

    ``estimator_factory`` must return a new unfitted estimator on each call.
    Put all learned preprocessing inside that estimator (for example, a
    scikit-learn ``Pipeline``) so scalers and encoders are fitted only on the
    training portion of each fold.

    The scorer receives the test target series and the estimator predictions.
    By default predictions come from ``estimator.predict``. Pass ``predictor``
    to use probabilities or another estimator output, for example
    ``lambda model, X: model.predict_proba(X)[:, 1]`` for ROC-AUC.
    The returned frame contains fold boundaries and the resulting score, with
    the mean and standard deviation of the score across folds attached in
    ``result.attrs["score_mean"]`` / ``result.attrs["score_std"]``.

    Set ``verbose=True`` to print one line per fold as it completes, which is
    useful for long-running walks where a silent hang is hard to diagnose.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not feature_cols:
        raise ValueError("feature_cols must contain at least one column")
    missing = [col for col in [*feature_cols, target_col] if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if data[[*feature_cols, target_col]].isnull().any().any():
        raise ValueError("data contains nulls in feature or target columns; clean them before validation")

    fold_rows: list[dict[str, Any]] = []
    fit_kwargs = dict(fit_kwargs or {})

    for fold in splitter.split_frames(data):
        train = data.iloc[fold.train_indices]
        test = data.iloc[fold.test_indices]
        estimator = estimator_factory()
        if estimator is None or not hasattr(estimator, "fit") or not hasattr(estimator, "predict"):
            raise TypeError("estimator_factory must return an object with fit() and predict() methods")

        estimator.fit(train.loc[:, feature_cols], train[target_col], **fit_kwargs)
        if predictor is None:
            predictions = estimator.predict(test.loc[:, feature_cols])
        else:
            predictions = predictor(estimator, test.loc[:, feature_cols])
        score = float(scorer(test[target_col], predictions))

        fold_rows.append({
            "fold": fold.fold,
            "train_start": data.index[fold.train_start],
            "train_end": data.index[fold.train_end - 1],
            "test_start": data.index[fold.test_start],
            "test_end": data.index[fold.test_end - 1],
            "train_size": fold.train_size,
            "test_size": fold.test_size,
            "gap_size": fold.gap_size,
            "score": score,
        })

        if verbose:
            print(
                f"[fold {fold.fold}] train={fold.train_size} rows "
                f"({data.index[fold.train_start]} -> {data.index[fold.train_end - 1]}), "
                f"test={fold.test_size} rows "
                f"({data.index[fold.test_start]} -> {data.index[fold.test_end - 1]}), "
                f"score={score:.6f}"
            )

    result = pd.DataFrame(fold_rows, columns=[
        "fold", "train_start", "train_end", "test_start", "test_end",
        "train_size", "test_size", "gap_size", "score",
    ])
    result.attrs["score_mean"] = result["score"].mean() if not result.empty else float("nan")
    result.attrs["score_std"] = result["score"].std() if not result.empty else float("nan")
    return result


__all__ = ["WalkForwardSplit", "WalkForwardSplitter", "walk_forward_evaluate"]
