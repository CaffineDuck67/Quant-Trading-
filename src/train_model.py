"""
Machine Learning training pipeline.

Trains Logistic Regression, Random Forest, XGBoost, and LightGBM
classifiers for next-day direction prediction, with cross-validation
and hyperparameter tuning.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from src.config import ml_cfg, MODELS_DIR
from src.utils import ensure_dir, setup_logger

logger = setup_logger(__name__)

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None  # type: ignore

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None  # type: ignore


# ── Feature Selection ────────────────────────────────────────────────────────

EXCLUDE_COLS = [
    "Open", "High", "Low", "Close", "Volume", "target",
    "Adj Close", "signal", "position_size",
]


def select_features(df: pd.DataFrame, target_col: str = "target") -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Separate features and target, dropping non-feature columns.

    Returns
    -------
    tuple
        (X, y, feature_names)
    """
    drop_cols = [c for c in EXCLUDE_COLS if c in df.columns]
    X = df.drop(columns=drop_cols + [target_col], errors="ignore")
    y = df[target_col]

    # Drop rows with NaN
    valid = X.notna().all(axis=1) & y.notna()
    X = X[valid]
    y = y[valid]

    feature_names = list(X.columns)
    logger.info("Selected %d features, %d samples", len(feature_names), len(X))
    return X, y, feature_names


# ── Model Factory ────────────────────────────────────────────────────────────

def _build_models() -> Dict[str, object]:
    """Return a dictionary of model name → sklearn-compatible estimator."""
    models: Dict[str, object] = {
        "Logistic Regression": LogisticRegression(**ml_cfg.lr_params),
        "Random Forest": RandomForestClassifier(**ml_cfg.rf_params),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(**ml_cfg.xgb_params)
    if LGBMClassifier is not None:
        models["LightGBM"] = LGBMClassifier(**ml_cfg.lgbm_params)
    return models


# ── Training ─────────────────────────────────────────────────────────────────

def train_test_split_time(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Tuple:
    """Time-based train/test split (no shuffling — respects temporal order).

    Parameters
    ----------
    X : pd.DataFrame
    y : pd.Series
    test_size : float

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test
    """
    split_idx = int(len(X) * (1 - test_size))
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


def train_models(
    X: pd.DataFrame,
    y: pd.Series,
    save: bool = True,
) -> Dict[str, Dict]:
    """Train all models, evaluate on test set, and optionally persist.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Binary target.
    save : bool
        If True, save each model and the scaler to disk.

    Returns
    -------
    dict
        Mapping of model name → results dict (model, scaler, metrics, etc.).
    """
    X_train, X_test, y_train, y_test = train_test_split_time(X, y, ml_cfg.test_size)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = _build_models()
    results: Dict[str, Dict] = {}

    for name, model in models.items():
        logger.info("Training %s ...", name)
        model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None

        # Metrics
        metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
        }
        if y_prob is not None:
            metrics["ROC AUC"] = roc_auc_score(y_test, y_prob)

        # Cross-validation on training set
        cv = StratifiedKFold(n_splits=ml_cfg.n_splits, shuffle=False)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")
        metrics["CV Mean Accuracy"] = cv_scores.mean()
        metrics["CV Std Accuracy"] = cv_scores.std()

        logger.info("%s — Accuracy: %.4f | ROC AUC: %.4f | CV: %.4f ± %.4f",
                     name, metrics["Accuracy"],
                     metrics.get("ROC AUC", 0),
                     metrics["CV Mean Accuracy"], metrics["CV Std Accuracy"])

        results[name] = {
            "model": model,
            "scaler": scaler,
            "metrics": metrics,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
        }

        if save:
            _save_model(name, model, scaler)

    return results


# ── Persistence ──────────────────────────────────────────────────────────────

def _save_model(name: str, model: object, scaler: StandardScaler) -> Path:
    """Save model and scaler to disk using joblib."""
    out_dir = ensure_dir(MODELS_DIR)
    safe_name = name.replace(" ", "_").lower()
    model_path = out_dir / f"{safe_name}_model.pkl"
    scaler_path = out_dir / f"{safe_name}_scaler.pkl"
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    logger.info("Saved %s to %s", name, model_path)
    return model_path


def load_model(name: str) -> Tuple[object, StandardScaler]:
    """Load a previously saved model and its scaler.

    Parameters
    ----------
    name : str
        Model name (e.g. "XGBoost").

    Returns
    -------
    tuple
        (model, scaler)
    """
    safe_name = name.replace(" ", "_").lower()
    model_path = MODELS_DIR / f"{safe_name}_model.pkl"
    scaler_path = MODELS_DIR / f"{safe_name}_scaler.pkl"
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    logger.info("Loaded %s from %s", name, model_path)
    return model, scaler
