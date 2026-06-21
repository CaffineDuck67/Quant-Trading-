"""Quick end-to-end pipeline verification."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import DataLoader
from src.indicators import TechnicalIndicators
from src.feature_engineering import FeatureEngineer
from src.strategies import get_strategy, STRATEGY_REGISTRY
from src.backtester import MultiBacktester
from src.metrics import compute_all_metrics

# 1. Load
df = DataLoader("data/raw/sample_data.csv").load()
print(f"Loaded: {df.shape}")

# 2. Indicators
df = TechnicalIndicators().apply_all(df)
print(f"After indicators: {df.shape}")

# 3. Features
df = FeatureEngineer().build(df)
print(f"After features: {df.shape}")

# 4. Run all strategies
strats = [get_strategy(n) for n in STRATEGY_REGISTRY]
multi = MultiBacktester(strats, df)
results = multi.run_all()

# 5. Print results
print("\n=== Strategy Results ===")
for name, res in results.items():
    m = compute_all_metrics(res["equity_curve"], res["trade_log"])
    print(f"\n{name}:")
    print(f"  Total Return:  {m['Total Return']:.2%}")
    print(f"  Sharpe Ratio:  {m['Sharpe Ratio']:.3f}")
    print(f"  Max Drawdown:  {m['Max Drawdown']:.2%}")
    print(f"  Win Rate:      {m['Win Rate']:.2%}")
    print(f"  Trades:        {m['Total Trades']}")

print("\nEnd-to-end pipeline verified successfully!")
