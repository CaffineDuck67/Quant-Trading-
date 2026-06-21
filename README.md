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
