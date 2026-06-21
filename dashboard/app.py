"""
Streamlit Dashboard - Quant Trading Research Platform.

Run with:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports work
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import strategy_cfg
from src.data_loader import DataLoader
from src.indicators import TechnicalIndicators
from src.feature_engineering import FeatureEngineer
from src.strategies import STRATEGY_REGISTRY, get_strategy
from src.backtester import Backtester, MultiBacktester
from src.metrics import compute_all_metrics, drawdown_series
from src.train_model import select_features, train_models
from src.explainability import ModelExplainer

# -- Page Config ---------------------------------------------------------------

st.set_page_config(
    page_title="Quant Trading Research Platform",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -- Helpers -------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_and_process(uploaded_file) -> pd.DataFrame:
    """Load CSV, apply indicators, and engineer features."""
    if uploaded_file is not None:
        tmp_path = PROJECT_ROOT / "data" / "raw" / "_uploaded.csv"
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_bytes(uploaded_file.getvalue())
        loader = DataLoader(tmp_path)
    else:
        default = PROJECT_ROOT / "data" / "raw" / "sample_data.csv"
        if not default.exists():
            return pd.DataFrame()
        loader = DataLoader(default)

    df = loader.load()
    df = TechnicalIndicators().apply_all(df)
    df = FeatureEngineer().build(df)
    return df


def plot_candlestick(df: pd.DataFrame, signals: pd.DataFrame | None = None) -> go.Figure:
    """Interactive Plotly candlestick chart with optional buy/sell markers."""
    fig = go.Figure(data=[go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="OHLC",
    )])
    if signals is not None and "signal" in signals.columns:
        buys = signals[signals["signal"] == 1]
        sells = signals[signals["signal"] == -1]
        fig.add_trace(go.Scatter(
            x=buys.index, y=buys["Close"], mode="markers",
            marker=dict(symbol="triangle-up", size=12, color="green"),
            name="Buy",
        ))
        fig.add_trace(go.Scatter(
            x=sells.index, y=sells["Close"], mode="markers",
            marker=dict(symbol="triangle-down", size=12, color="red"),
            name="Sell",
        ))
    fig.update_layout(
        template="plotly_dark", height=500,
        xaxis_rangeslider_visible=False,
        title="Candlestick Chart with Signals",
    )
    return fig


def plot_equity(equity: pd.Series, name: str = "Strategy") -> go.Figure:
    """Equity curve line chart."""
    fig = go.Figure(go.Scatter(x=equity.index, y=equity.values, mode="lines", name=name))
    fig.update_layout(
        template="plotly_dark", height=400,
        title=f"{name} - Equity Curve",
        xaxis_title="Date", yaxis_title="Portfolio Value ($)",
    )
    return fig


def plot_drawdown(equity: pd.Series) -> go.Figure:
    """Drawdown area chart."""
    dd = drawdown_series(equity)
    fig = go.Figure(go.Scatter(x=dd.index, y=dd.values * 100, fill="tozeroy", name="Drawdown %"))
    fig.update_layout(
        template="plotly_dark", height=300,
        title="Drawdown (%)",
        xaxis_title="Date", yaxis_title="Drawdown %",
    )
    return fig


# -- Sidebar -------------------------------------------------------------------

st.sidebar.title("Controls")
uploaded_file = st.sidebar.file_uploader("Upload CSV (OHLCV)", type=["csv"])
strategy_name = st.sidebar.selectbox("Strategy", list(STRATEGY_REGISTRY.keys()))
run_backtest = st.sidebar.button("Run Backtest", use_container_width=True)
run_ml = st.sidebar.button("Train ML Models", use_container_width=True)

# -- Main ----------------------------------------------------------------------

st.title("Quant Trading Research Platform")
st.markdown("---")

# Load data
with st.spinner("Loading data..."):
    df = load_and_process(uploaded_file)

if df.empty:
    st.warning(
        "No data found. Upload a CSV via the sidebar or place a file at "
        "`data/raw/sample_data.csv`. Expected columns: Date, Open, High, Low, Close, Volume."
    )
    st.stop()

# -- Tabs ----------------------------------------------------------------------

tab_market, tab_backtest, tab_ml, tab_explain = st.tabs([
    "Market Data", "Backtester", "ML Models", "Explainability",
])

# TAB: Market Data