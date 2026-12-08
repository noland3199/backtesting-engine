# Backtesting Engine

A compact, well-tested Python backtesting engine for systematic trading
strategies. It imports historical market data, runs strategies, computes
risk/return metrics (Sharpe, Sortino, max drawdown, CAGR, Calmar, …) and plots
equity curves with an underwater drawdown panel.

It runs **with no network access** out of the box by generating synthetic price
data, and reads your own CSVs when you have them.

## Layout

```
backtester/
  data.py         data import: CSV loader + synthetic generators (GBM, regimes)
  strategies.py   Strategy base class + 4 built-in strategies
  engine.py       the backtest engine (signals -> returns -> equity -> metrics)
  metrics.py      Sharpe, Sortino, max drawdown, CAGR, Calmar, etc.
  plotting.py     equity-curve + drawdown charts
run_backtest.py   command-line driver / demo
tests/            test suite (pytest, 16 tests)
```

## Quick start

```bash
pip install -r requirements.txt

# Demo on synthetic regime-switching data, saves a chart:
python run_backtest.py --output equity_curves.png

# On a pure random walk (shows strategies *can't* beat an unbeatable market):
python run_backtest.py --data random-walk

# On your own data:
python run_backtest.py --csv AAPL.csv --output aapl.png
```

Use it as a library:

```python
from backtester import Backtester, default_strategies
from backtester.data import load_csv, generate_trending
from backtester.metrics import performance_table
from backtester.plotting import plot_equity_curves

prices = generate_trending(n_days=1500, seed=42)   # or load_csv("AAPL.csv")
bt = Backtester(initial_capital=100_000, cost_bps=5)

results   = bt.run_many(default_strategies(), prices)
benchmark = bt.buy_and_hold(prices)

perf = {n: r.performance for n, r in results.items()}
perf[benchmark.name] = benchmark.performance
print(performance_table(perf))

plot_equity_curves(results, benchmark=benchmark, path="equity.png")
```

## Strategies

| Strategy | Idea | Key parameters |
|---|---|---|
| **MA Crossover** | Long when fast MA > slow MA (trend following) | `fast`, `slow`, `allow_short` |
| **Momentum** | Long when the trailing N-period return is positive | `lookback`, `threshold` |
| **Mean Reversion** | Fade extremes: buy low / sell high on a rolling z-score | `window`, `entry_z`, `exit_z` |
| **Signal Processing** | Butterworth low-pass filter on log-price; trade the slope | `cutoff`, `order`, `zero_phase` |

Write your own by subclassing `Strategy` and returning a target-position series
(roughly in `[-1, +1]`) from `generate_signals`.

## Metrics

- **Sharpe / Sortino** – annualised risk-adjusted return (total vs downside vol).
- **Max drawdown** – worst peak-to-trough decline of the equity curve.
- **CAGR** – compound annual growth rate.
- **Calmar** – CAGR divided by |max drawdown|.
- **Win rate / exposure / trades** – behavioural diagnostics.

## How results stay honest

- **No look-ahead bias.** A signal computed at the close of bar *t* is only
  acted on from bar *t+1* (`position = signal.shift(1)`). This is unit-tested.
- **Transaction costs** are charged on turnover each bar (in basis points).
- The **Signal Processing** strategy is **causal by default**. A zero-phase
  option (`zero_phase=True`) exists for visualisation only — it reads future
  prices and emits a warning, because that would inflate a backtest.
- On a pure random walk, the strategies correctly *fail* to beat buy-and-hold;
  on data with real structure (regimes), trend followers correctly profit. The
  engine rewards signal only when signal exists.

## Using real market data

The engine reads any CSV with a `Date` column and `Close` (or `Adj Close`).
For example, export from a provider, or with `yfinance`:

```python
import yfinance as yf
yf.download("AAPL", start="2015-01-01").to_csv("AAPL.csv")
```

Then: `python run_backtest.py --csv AAPL.csv`.

## Tests

```bash
pip install pytest
pytest -q
```

Covers metric correctness against hand calculations, the no-look-ahead property,
cost effects, and each strategy's output.
