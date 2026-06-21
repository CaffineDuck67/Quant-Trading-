"""
Explainable AI module using SHAP.

Provides model-agnostic and tree-specific SHAP explainers to produce
summary plots, waterfall plots, dependence plots, and feature importance
rankings.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import REPORTS_DIR
from src.utils import ensure_dir, setup_logger

logger = setup_logger(__name__)


class ModelExplainer:
    """Generate SHAP-based explanations for a trained model.

    Parameters
    ----------
    model : object
        Trained sklearn-compatible model.
    X : pd.DataFrame
        Feature matrix used for explanation (typically the test set).
    feature_names : list of str, optional
        Feature names. Inferred from *X* if not provided.
    """

    def __init__(
        self,
        model: object,
        X: pd.DataFrame,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        self.model = model
        self.X = X
        self.feature_names = feature_names or list(X.columns)
        self.explainer = self._create_explainer()
        self.shap_values = self._compute_shap_values()
        logger.info("ModelExplainer ready for %d samples, %d features",
                     len(X), len(self.feature_names))

    # ── Explainer Setup ──────────────────────────────────────────────────────

    def _create_explainer(self):
        """Choose the best SHAP explainer for the model type."""
        model_type = type(self.model).__name__
        tree_models = {"XGBClassifier", "LGBMClassifier", "RandomForestClassifier",
                       "GradientBoostingClassifier", "DecisionTreeClassifier"}

        if model_type in tree_models:
            logger.info("Using TreeExplainer for %s", model_type)
            return shap.TreeExplainer(self.model)
        else:
            logger.info("Using KernelExplainer for %s (using background sample)", model_type)
            background = shap.sample(self.X, min(100, len(self.X)))
            return shap.KernelExplainer(self.model.predict_proba, background)

    def _compute_shap_values(self) -> np.ndarray:
        """Compute SHAP values; for multi-output take the positive class."""
        values = self.explainer.shap_values(self.X)
        # For binary classification, some explainers return a list [class0, class1]
        if isinstance(values, list):
            values = values[1]  # positive class
        return values

    # ── Plots ────────────────────────────────────────────────────────────────

    def summary_plot(self, max_display: int = 20, save: bool = True) -> plt.Figure:
        """SHAP beeswarm summary plot.

        Parameters
        ----------
        max_display : int
            Maximum number of features to display.
        save : bool
            If True, save to reports directory.

        Returns
        -------
        matplotlib.figure.Figure
        """
        fig = plt.figure(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values, self.X,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
        )
        if save:
            self._save_fig(fig, "shap_summary.png")
        plt.close(fig)
        return fig

    def feature_importance_plot(self, max_display: int = 20, save: bool = True) -> plt.Figure:
        """Bar plot of mean absolute SHAP values.

        Parameters
        ----------
        max_display : int
        save : bool

        Returns
        -------
        matplotlib.figure.Figure
        """
        fig = plt.figure(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values, self.X,
            feature_names=self.feature_names,
            plot_type="bar",
            max_display=max_display,
            show=False,
        )
        if save:
            self._save_fig(fig, "shap_feature_importance.png")
        plt.close(fig)
        return fig

    def waterfall_plot(self, index: int = 0, max_display: int = 15, save: bool = True) -> plt.Figure:
        """Waterfall plot for a single prediction.

        Parameters
        ----------
        index : int
            Row index in *X* to explain.
        max_display : int
        save : bool

        Returns
        -------
        matplotlib.figure.Figure
        """
        fig = plt.figure(figsize=(12, 8))
        explanation = shap.Explanation(
            values=self.shap_values[index],
            base_values=self.explainer.expected_value if isinstance(self.explainer.expected_value, float)
                       else self.explainer.expected_value[1],
            data=self.X.iloc[index].values,
            feature_names=self.feature_names,
        )
        shap.waterfall_plot(explanation, max_display=max_display, show=False)
        if save:
            self._save_fig(fig, f"shap_waterfall_{index}.png")
        plt.close(fig)
        return fig

    def dependence_plot(self, feature: str, save: bool = True) -> plt.Figure:
        """SHAP dependence plot for a single feature.

        Parameters
        ----------
        feature : str
            Feature name.
        save : bool

        Returns
        -------
        matplotlib.figure.Figure
        """
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)
        shap.dependence_plot(feature, self.shap_values, self.X,
                             feature_names=self.feature_names, ax=ax, show=False)
        if save:
            safe_name = feature.replace(" ", "_")
            self._save_fig(fig, f"shap_dependence_{safe_name}.png")
        plt.close(fig)
        return fig

    # ── Feature Importance Ranking ───────────────────────────────────────────

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Return a DataFrame of features ranked by mean |SHAP|.

        Parameters
        ----------
        top_n : int

        Returns
        -------
        pd.DataFrame
        """
        importance = np.abs(self.shap_values).mean(axis=0)
        df = pd.DataFrame({
            "Feature": self.feature_names,
            "Mean_ABS_SHAP": importance,
        }).sort_values("Mean_ABS_SHAP", ascending=False).head(top_n).reset_index(drop=True)
        return df

    def interpretation_report(self) -> Dict:
        """Generate a structured interpretation report.

        Returns
        -------
        dict
            Keys: ``top_features``, ``base_value``, ``mean_shap``,
            ``positive_ratio``.
        """
        top_features = self.get_feature_importance(10)
        base_val = self.explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(base_val[1])
        return {
            "top_features": top_features.to_dict(orient="records"),
            "base_value": base_val,
            "mean_shap": float(np.mean(self.shap_values)),
            "std_shap": float(np.std(self.shap_values)),
        }

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _save_fig(fig: plt.Figure, filename: str) -> Path:
        out_dir = ensure_dir(REPORTS_DIR)
        path = out_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved figure to %s", path)
        return path
