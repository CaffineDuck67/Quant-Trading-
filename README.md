# 📈 Quant Trading Research Platform

A production-grade end-to-end quantitative trading research platform built in Python. Combines backtesting, machine learning, explainable AI, and an interactive dashboard for institutional-quality financial research.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Architecture

```
┌─────────────┐    ┌──────────────────┐    ┌──────────────┐
│  CSV Data   │───▶│  Data Pipeline   │───▶│  Processed   │
│  (Raw OHLCV)│    │  Clean + Validate│    │  Data Store  │
└─────────────┘    └──────────────────┘    └──────────────┘
                          │
              ┌───────────┼───────────┐
              ▼           ▼           ▼
     ┌──────────────┐ ┌────────┐ ┌──────────┐
     │  Technical   │ │Feature │ │  ML      │
     │  Indicators  │ │Engineer│ │  Training│
     └──────┬───────┘ └───┬────┘ └────┬─────┘
            │             │           │
            ▼             ▼           ▼
     ┌──────────────┐ ┌────────────────────┐
     │  Strategies  │ │  Prediction Engine │
     │  (5 types)   │ │  (4 ML models)     │
     └──────┬───────┘ └────────┬───────────┘
            │                  │
            ▼                  ▼
     ┌──────────────┐   ┌──────────────┐
     │  Backtester  │   │  SHAP/XAI    │
     │  + Metrics   │   │  Explainer   │
     └──────┬───────┘   └──────┬───────┘
            │                  │
            └────────┬─────────┘
                     ▼
            ┌──────────────────┐
            │   Streamlit      │
            │   Dashboard      │
            └──────────────────┘
```

## Features

- **Data Pipeline**: CSV ingestion with validation, outlier capping, deduplication, and missing-value handling
- **10 Technical Indicators**: SMA, EMA, RSI, MACD, Bollinger Bands, ATR, ADX, Stochastic, OBV, VWAP
- **50+ Engineered Features**: Lag features, rolling statistics, volatility estimators, momentum, trend, and volume features
- **5 Trading Strategies**: MA Crossover, RSI Reversal, Bollinger Mean Reversion, MACD Trend Following, Breakout
- **Backtesting Engine**: Event-driven with commission, slippage, position sizing, and trade logging
- **15 Quantitative Metrics**: Sharpe, Sortino, Calmar, Alpha, Beta, Information Ratio, Profit Factor, and more
- **4 ML Models**: Logistic Regression, Random Forest, XGBoost, LightGBM with cross-validation
- **Explainable AI**: SHAP summary, waterfall, dependence plots, and feature importance
- **Interactive Dashboard**: Streamlit app with Plotly charts, CSV upload, and result downloads

## Project Structure

```
quant-trading-platform/
├── data/
│   ├── raw/                    # Raw CSV files
│   └── processed/              # Cleaned datasets
├── notebooks/
│   ├── EDA.ipynb              # Exploratory Data Analysis
│   └── Research.ipynb         # Research & experimentation
├── src/
│   ├── config.py              # Global configuration (dataclasses)
│   ├── data_loader.py         # Data ingestion & cleaning pipeline
│   ├── indicators.py          # Technical indicators (pure pandas/numpy)
│   ├── feature_engineering.py # Feature generation pipeline
│   ├── strategies.py          # 5 trading strategies (OOP)
│   ├── backtester.py          # Event-driven backtesting engine
│   ├── portfolio.py           # Cash, position, and trade tracking
│   ├── metrics.py             # 15 institutional performance metrics
│   ├── train_model.py         # ML training, CV, and persistence
│   ├── predict.py             # Inference engine
│   ├── explainability.py      # SHAP-based model explanations
│   └── utils.py               # Logging, validation, formatting
├── models/                     # Saved model artifacts (joblib)
├── reports/                    # Generated charts and reports
├── dashboard/
│   └── app.py                 # Streamlit interactive dashboard
├── scripts/
│   └── generate_sample_data.py # Synthetic OHLCV data generator
├── tests/
│   └── test_core.py           # Unit tests
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/caffineduck67/quant-tradin.git
cd quant-trading-platform
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

### 2. Generate Sample Data

```bash
python scripts/generate_sample_data.py
```

This creates `data/raw/sample_data.csv` with 1,500 days of synthetic OHLCV data generated using Geometric Brownian Motion.

### 3. Use Your Own Data

Place any CSV with columns `Date, Open, High, Low, Close, Volume` into `data/raw/`.

### 4. Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard provides:
- **Market Data** tab: Explore price history, overlay indicators
- **Backtester** tab: Select strategy, run backtest, view metrics + equity curve
- **ML Models** tab: Train all 4 models, compare performance, view ROC/confusion matrices
- **Explainability** tab: SHAP analysis for model interpretation

## Programmatic Usage

```python
from src.data_loader import DataLoader
from src.indicators import TechnicalIndicators
from src.feature_engineering import FeatureEngineer
from src.strategies import get_strategy
from src.backtester import Backtester
from src.metrics import compute_all_metrics

# 1. Load & process
df = DataLoader("data/raw/sample_data.csv").load()
df = TechnicalIndicators().apply_all(df)
df = FeatureEngineer().build(df)

# 2. Generate signals & backtest
strategy = get_strategy("MA Crossover")
df_signals = strategy.generate_signals(df)
result = Backtester(strategy, df_signals).run()

# 3. Evaluate
metrics = compute_all_metrics(result["equity_curve"], result["trade_log"])
print(metrics)
```

## Configuration

All parameters are centralized in `src/config.py` using Python dataclasses:

| Config Class | Key Parameters |
|---|---|
| `DataConfig` | Column names, test size |
| `IndicatorConfig` | SMA/EMA windows, RSI period, MACD params, BB width |
| `FeatureConfig` | Lag days, rolling windows, volatility window |
| `StrategyConfig` | Capital, commission, slippage, MA periods, RSI thresholds |
| `MLConfig` | Model hyperparameters, CV splits, test size |

## Tech Stack

| Layer | Technologies |
|---|---|
| Data Processing | pandas, numpy |
| ML / Models | scikit-learn, XGBoost, LightGBM |
| Explainability | SHAP |
| Visualization | Plotly, Matplotlib |
| Dashboard | Streamlit |
| Persistence | joblib |

## Resume Bullet Points

- Designed and built an end-to-end quantitative trading research platform with data ingestion, 10 technical indicators, 50+ engineered features, and 5 rule-based trading strategies
- Developed an event-driven backtesting engine with commission modeling, slippage simulation, position sizing, and 15 institutional-grade performance metrics (Sharpe, Sortino, Calmar, Alpha, Beta)
- Trained and compared 4 ML models (Logistic Regression, Random Forest, XGBoost, LightGBM) for next-day market direction prediction with 5-fold cross-validation
- Implemented SHAP-based explainable AI (summary, waterfall, dependence plots) for model interpretability and feature importance analysis
- Built an interactive Streamlit dashboard with Plotly visualizations for market exploration, strategy backtesting, ML model comparison, and XAI analysis
- Applied clean architecture principles with modular OOP design, type hints, logging, config dataclasses, and reusable components across 12 source modules

## License

MIT License. See [LICENSE](LICENSE) for details.
