"""
Prediction module.

Loads trained models and generates predictions on new data,
including probability estimates and confidence levels.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.train_model import load_model, select_features
from src.utils import setup_logger

logger = setup_logger(__name__)


class Predictor:
    """Generate predictions from a trained model.

    Parameters
    ----------
    model_name : str
        Name of the model to load (e.g. "XGBoost").
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.model, self.scaler = load_model(model_name)
        logger.info("Predictor initialized with %s", model_name)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions for each row in *df*.

        Parameters
        ----------
        df : pd.DataFrame
            Feature-engineered DataFrame (same schema used during training).

        Returns
        -------
        pd.DataFrame
            Input DataFrame with ``prediction`` and ``probability`` columns.
        """
        X, _, feature_names = select_features(df)

        # Ensure same feature columns
        missing = set(self._expected_features()) - set(X.columns)
        if missing:
            logger.warning("Missing features: %s — filling with 0", missing)
            for col in missing:
                X[col] = 0
        X = X[self._expected_features()]

        X_scaled = self.scaler.transform(X)
        df = df.loc[X.index].copy()
        df["prediction"] = self.model.predict(X_scaled)
        if hasattr(self.model, "predict_proba"):
            df["probability"] = self.model.predict_proba(X_scaled)[:, 1]
        else:
            df["probability"] = df["prediction"].astype(float)
        return df

    def predict_latest(self, df: pd.DataFrame) -> Dict:
        """Predict for the most recent bar only.

        Parameters
        ----------
        df : pd.DataFrame
            Feature-engineered DataFrame.

        Returns
        -------
        dict
            ``{prediction, probability, signal}``
        """
        X, _, feature_names = select_features(df)
        missing = set(self._expected_features()) - set(X.columns)
        if missing:
            for col in missing:
                X[col] = 0
        X = X[self._expected_features()]

        latest = X.iloc[[-1]]
        latest_scaled = self.scaler.transform(latest)
        pred = int(self.model.predict(latest_scaled)[0])
        prob = float(self.model.predict_proba(latest_scaled)[0, 1]) if hasattr(self.model, "predict_proba") else float(pred)

        signal = "BUY" if pred == 1 else "SELL"
        confidence = prob if pred == 1 else 1 - prob

        return {
            "prediction": pred,
            "probability": prob,
            "signal": signal,
            "confidence": confidence,
        }

    def _expected_features(self) -> list:
        """Get the feature names the model was trained on."""
        if hasattr(self.model, "feature_names_in_"):
            return list(self.model.feature_names_in_)
        # Fallback: try n_features_in_
        n = getattr(self.model, "n_features_in_", None)
        if n is not None:
            logger.warning("Model has no feature_names_in_; using positional features")
            return [f"feature_{i}" for i in range(n)]
        raise RuntimeError("Cannot determine expected features from model.")
