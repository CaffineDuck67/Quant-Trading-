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
with tab_market:
    st.subheader("Market Data Explorer")
    col1, col2 = st.columns([3, 1])
    with col2:
        st.metric("Rows", f"{len(df):,}")
        st.metric("Columns", f"{len(df.columns)}")
        if "Daily_Return" in df.columns:
            st.metric("Mean Daily Return", f"{df['Daily_Return'].mean():.4f}")
    with col1:
        fig = go.Figure(go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"],
        ))
        fig.update_layout(template="plotly_dark", height=500,
                          xaxis_rangeslider_visible=False, title="Price History")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Indicator Overlay")
    indicator_cols = [c for c in df.columns if any(k in c for k in ["SMA", "EMA", "RSI", "MACD", "BB", "ATR"])]
    selected_ind = st.multiselect("Select indicators", indicator_cols, default=indicator_cols[:4])
    if selected_ind:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close"))
        for col in selected_ind:
            fig2.add_trace(go.Scatter(x=df.index, y=df[col], name=col))
        fig2.update_layout(template="plotly_dark", height=400, title="Selected Indicators")
        st.plotly_chart(fig2, use_container_width=True)

    with st.expander("View Raw Data"):
        st.dataframe(df.head(100))

# TAB: Backtester
with tab_backtest:
    st.subheader("Strategy Backtesting")

    if run_backtest:
        with st.spinner("Running backtest..."):
            strat = get_strategy(strategy_name)
            df_signals = strat.generate_signals(df)
            bt = Backtester(strategy=strat, data=df_signals)
            result = bt.run()

        st.session_state["bt_result"] = result
        st.session_state["bt_signals"] = df_signals

    if "bt_result" in st.session_state:
        result = st.session_state["bt_result"]
        equity = result["equity_curve"]
        trade_df = result["trade_log"]
        signals_df = st.session_state["bt_signals"]

        # Metrics
        metrics = compute_all_metrics(equity, trade_df)
        st.markdown("### Performance Metrics")
        cols = st.columns(4)
        metric_items = list(metrics.items())
        for i, (k, v) in enumerate(metric_items):
            with cols[i % 4]:
                if "Return" in k or "Drawdown" in k or "Win" in k:
                    st.metric(k, f"{v:.2%}")
                elif "Ratio" in k or "Factor" in k:
                    st.metric(k, f"{v:.3f}")
                elif "Trades" in k:
                    st.metric(k, f"{int(v)}")
                else:
                    st.metric(k, f"{v:,.2f}")

        # Charts
        st.plotly_chart(plot_candlestick(df, signals_df), use_container_width=True)
        st.plotly_chart(plot_equity(equity, result["strategy_name"]), use_container_width=True)
        st.plotly_chart(plot_drawdown(equity), use_container_width=True)

        # Trade log
        with st.expander("Trade Log"):
            st.dataframe(trade_df)

        # Multi-strategy comparison
        st.markdown("### Multi-Strategy Comparison")
        if st.button("Compare All Strategies"):
            with st.spinner("Running all strategies..."):
                all_strats = [get_strategy(n) for n in STRATEGY_REGISTRY]
                multi = MultiBacktester(all_strats, df)
                all_results = multi.run_all()

            fig_eq = go.Figure()
            comparison_rows = []
            for name, res in all_results.items():
                eq = res["equity_curve"]
                fig_eq.add_trace(go.Scatter(x=eq.index, y=eq.values, name=name))
                m = compute_all_metrics(eq, res["trade_log"])
                m["Strategy"] = name
                comparison_rows.append(m)

            fig_eq.update_layout(template="plotly_dark", height=500,
                                 title="Equity Curves - All Strategies")
            st.plotly_chart(fig_eq, use_container_width=True)

            comp_df = pd.DataFrame(comparison_rows).set_index("Strategy")
            st.dataframe(comp_df)

        # Download
        csv_buf = io.StringIO()
        equity.to_csv(csv_buf, header=True)
        st.download_button(
            "Download Equity Curve",
            data=csv_buf.getvalue(),
            file_name=f"{result['strategy_name']}_equity.csv",
            mime="text/csv",
        )
    else:
        st.info("Select a strategy in the sidebar and click **Run Backtest**.")

# TAB: ML Models
with tab_ml:
    st.subheader("Machine Learning - Next-Day Direction Prediction")

    if run_ml:
        with st.spinner("Training models (this may take a minute)..."):
            ml_df = df.dropna()
            X, y, feature_names = select_features(ml_df)
            results = train_models(X, y, save=True)

        st.session_state["ml_results"] = results
        st.session_state["ml_features"] = feature_names
        st.session_state["ml_X"] = X

    if "ml_results" in st.session_state:
        results = st.session_state["ml_results"]

        # Metrics comparison table
        st.markdown("### Model Comparison")
        rows = []
        for name, res in results.items():
            row = {"Model": name}
            row.update(res["metrics"])
            rows.append(row)
        comp_df = pd.DataFrame(rows).set_index("Model")
        st.dataframe(comp_df.style.format("{:.4f}"))

        # ROC Curves
        st.markdown("### ROC Curves")
        fig_roc = go.Figure()
        from sklearn.metrics import roc_curve, auc
        for name, res in results.items():
            if res["y_prob"] is not None:
                fpr, tpr, _ = roc_curve(res["y_test"], res["y_prob"])
                roc_auc = auc(fpr, tpr)
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC={roc_auc:.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                     line=dict(dash="dash", color="gray"), name="Random"))
        fig_roc.update_layout(template="plotly_dark", height=500,
                              title="ROC Curves", xaxis_title="FPR", yaxis_title="TPR")
        st.plotly_chart(fig_roc, use_container_width=True)

        # Confusion Matrices
        st.markdown("### Confusion Matrices")
        cols = st.columns(min(len(results), 4))
        for i, (name, res) in enumerate(results.items()):
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(res["y_test"], res["y_pred"])
            fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                               labels=dict(x="Predicted", y="Actual"),
                               title=f"{name}")
            fig_cm.update_layout(template="plotly_dark", height=350)
            cols[i % len(cols)].plotly_chart(fig_cm, use_container_width=True)

        # Feature importance from best model
        best_name = max(results, key=lambda n: results[n]["metrics"].get("ROC AUC", 0))
        st.markdown(f"### Feature Importance - Best Model ({best_name})")
        best_model = results[best_name]["model"]
        if hasattr(best_model, "feature_importances_"):
            imp = pd.DataFrame({
                "Feature": st.session_state["ml_features"],
                "Importance": best_model.feature_importances_,
            }).sort_values("Importance", ascending=False).head(20)
            fig_imp = px.bar(imp, x="Importance", y="Feature", orientation="h",
                             title=f"Top 20 Feature Importances ({best_name})")
            fig_imp.update_layout(template="plotly_dark", height=600, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_imp, use_container_width=True)

    else:
        st.info("Click **Train ML Models** in the sidebar.")

# TAB: Explainability
with tab_explain:
    st.subheader("Explainable AI - SHAP Analysis")

    if "ml_results" in st.session_state:
        results = st.session_state["ml_results"]
        feature_names = st.session_state["ml_features"]
        X = st.session_state["ml_X"]

        model_choice = st.selectbox("Select model for explanation", list(results.keys()))

        if st.button("Generate SHAP Explanations"):
            with st.spinner("Computing SHAP values..."):
                explainer = ModelExplainer(
                    model=results[model_choice]["model"],
                    X=X.iloc[:200],
                    feature_names=feature_names,
                )
                st.session_state["explainer"] = explainer

        if "explainer" in st.session_state:
            exp = st.session_state["explainer"]

            # Summary plot
            st.markdown("### SHAP Summary Plot")
            fig_sum = exp.summary_plot(save=False)
            st.pyplot(fig_sum)

            # Feature importance
            st.markdown("### Feature Importance (Mean |SHAP|)")
            imp_df = exp.get_feature_importance(20)
            fig_bar = px.bar(imp_df, x="Mean_ABS_SHAP", y="Feature", orientation="h",
                             title="SHAP Feature Importance")
            fig_bar.update_layout(template="plotly_dark", height=500,
                                  yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_bar, use_container_width=True)

            # Waterfall
            st.markdown("### Waterfall Plot (First Sample)")
            fig_wf = exp.waterfall_plot(index=0, save=False)
            st.pyplot(fig_wf)

            # Dependence
            st.markdown("### Dependence Plot")
            dep_feature = st.selectbox("Select feature", feature_names[:30])
            fig_dep = exp.dependence_plot(dep_feature, save=False)
            st.pyplot(fig_dep)

            # Interpretation report
            st.markdown("### Interpretation Report")
            report = exp.interpretation_report()
            st.json(report)

    else:
        st.info("Train ML models first (ML Models tab), then generate explanations here.")
