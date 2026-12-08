#!/usr/bin/env python3
"""
Command-line entry point for the backtesting engine.

Examples
--------
# Run the built-in strategies on synthetic data and save an equity chart:
python run_backtest.py --output equity_curves.png

# Run on your own CSV (needs a Date column and Close / Adj Close):
python run_backtest.py --csv AAPL.csv --output aapl_equity.png

# Tune costs, capital and the risk-free rate:
python run_backtest.py --capital 250000 --cost-bps 2 --risk-free 0.03
"""

from __future__ import annotations

import argparse

import pandas as pd

from backtester import Backtester, default_strategies
from backtester.data import generate_gbm, generate_trending, load_csv
from backtester.metrics import performance_table
from backtester.plotting import plot_equity_curves


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backtesting engine demo / CLI.")
    p.add_argument("--csv", type=str, default=None,
                   help="Path to an OHLCV CSV. If omitted, synthetic data is used.")
    p.add_argument("--capital", type=float, default=100_000.0,
                   help="Initial capital (default 100000).")
    p.add_argument("--cost-bps", type=float, default=5.0,
                   help="Transaction cost per unit turnover, in bps (default 5).")
    p.add_argument("--risk-free", type=float, default=0.0,
                   help="Annual risk-free rate for Sharpe/Sortino (default 0).")
    p.add_argument("--periods-per-year", type=int, default=252,
                   help="Bars per year: 252 daily, 52 weekly, 12 monthly.")
    p.add_argument("--days", type=int, default=1500,
                   help="Number of synthetic days if no CSV is given.")
    p.add_argument("--data", choices=["trending", "random-walk"], default="trending",
                   help="Synthetic data type when no CSV: 'trending' has real "
                        "momentum to detect; 'random-walk' is pure GBM.")
    p.add_argument("--output", type=str, default="equity_curves.png",
                   help="Where to save the equity-curve chart.")
    p.add_argument("--no-plot", action="store_true", help="Skip chart generation.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.csv:
        prices = load_csv(args.csv)
        source = args.csv
    elif args.data == "trending":
        prices = generate_trending(n_days=args.days, seed=42)
        source = f"synthetic trending / regime-switching ({args.days} days)"
    else:
        prices = generate_gbm(n_days=args.days, mu=0.09, sigma=0.22, seed=42)
        source = f"synthetic random-walk / GBM ({args.days} days)"

    print(f"Data source : {source}")
    print(f"Date range  : {prices.index[0].date()} -> {prices.index[-1].date()} "
          f"({len(prices)} bars)\n")

    bt = Backtester(
        initial_capital=args.capital,
        cost_bps=args.cost_bps,
        risk_free=args.risk_free,
        periods_per_year=args.periods_per_year,
    )

    results = bt.run_many(default_strategies(), prices)
    benchmark = bt.buy_and_hold(prices)

    # Metrics table (strategies + benchmark).
    perf = {name: r.performance for name, r in results.items()}
    perf[benchmark.name] = benchmark.performance
    table = performance_table(perf)

    with pd.option_context("display.width", 160, "display.max_columns", None):
        print("Performance summary")
        print("=" * 100)
        print(table.to_string())
        print()

    if not args.no_plot:
        plot_equity_curves(
            results, benchmark=benchmark,
            title="Backtest — Equity Curves", path=args.output,
        )
        print(f"Saved equity-curve chart to: {args.output}")


if __name__ == "__main__":
    main()
