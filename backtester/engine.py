"""
The backtesting engine.

Pipeline for a single strategy on a single instrument:

    prices ->  strategy.generate_signals()  ->  target positions
           ->  shift by one bar (no look-ahead)
           ->  position * asset_return  -  transaction_costs
           ->  per-bar strategy returns
           ->  cumulative product  ->  equity curve
           ->  metrics

Key modelling choices
---------------------
* **No look-ahead bias.** A signal computed from the close of bar *t* can only
  be acted on from bar *t+1*, so positions are ``signal.shift(1)``.
* **Transaction costs.** Charged on the *turnover* (absolute change in
  position) each bar, in basis points. This captures both commissions and a
  crude slippage estimate.
* **Returns.** Simple percentage returns of the (adjusted) close.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import Performance, compute_performance
from .strategies import Strategy


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series          # equity curve, starts at `initial_capital`
    returns: pd.Series         # per-bar strategy returns (net of costs)
    positions: pd.Series       # position actually held each bar (post-shift)
    performance: Performance   # summary metrics

    @property
    def equity_normalised(self) -> pd.Series:
        """Equity rebased to 1.0 at the start -- handy for overlay plots."""
        return self.equity / self.equity.iloc[0]


class Backtester:
    """Run strategies against a price series and score them.

    Parameters
    ----------
    initial_capital : float
        Starting equity for each run.
    cost_bps : float
        Round-trip-agnostic per-unit-turnover cost in basis points. A value of
        5 means 0.05% is charged on the fraction of capital traded each bar.
    risk_free : float
        Annual risk-free rate used by Sharpe / Sortino.
    periods_per_year : int
        252 for daily bars, 52 weekly, 12 monthly, etc.
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        cost_bps: float = 5.0,
        risk_free: float = 0.0,
        periods_per_year: int = 252,
    ):
        self.initial_capital = float(initial_capital)
        self.cost_rate = cost_bps / 10_000.0
        self.risk_free = risk_free
        self.periods_per_year = periods_per_year

    def run(self, strategy: Strategy, prices: pd.DataFrame) -> BacktestResult:
        """Backtest one strategy on one instrument."""
        close = prices["close"].astype(float)
        asset_returns = close.pct_change().fillna(0.0)

        # Target positions from the strategy, then shift to remove look-ahead.
        target = strategy.generate_signals(prices).reindex(close.index).fillna(0.0)
        held = target.shift(1).fillna(0.0)

        # Turnover = how much the position changed this bar; costs scale with it.
        turnover = held.diff().abs().fillna(held.abs())
        costs = turnover * self.cost_rate

        strat_returns = held * asset_returns - costs
        equity = self.initial_capital * (1.0 + strat_returns).cumprod()

        perf = compute_performance(
            returns=strat_returns,
            equity=equity,
            positions=held,
            risk_free=self.risk_free,
            periods_per_year=self.periods_per_year,
        )
        return BacktestResult(
            name=strategy.name,
            equity=equity,
            returns=strat_returns,
            positions=held,
            performance=perf,
        )

    def run_many(
        self, strategies: list[Strategy], prices: pd.DataFrame
    ) -> dict[str, BacktestResult]:
        """Backtest several strategies on the same instrument."""
        return {s.name: self.run(s, prices) for s in strategies}

    def buy_and_hold(self, prices: pd.DataFrame, name: str = "Buy & Hold") -> BacktestResult:
        """A passive long benchmark for comparison."""
        close = prices["close"].astype(float)
        asset_returns = close.pct_change().fillna(0.0)
        equity = self.initial_capital * (1.0 + asset_returns).cumprod()
        positions = pd.Series(1.0, index=close.index)
        perf = compute_performance(
            returns=asset_returns,
            equity=equity,
            positions=positions,
            risk_free=self.risk_free,
            periods_per_year=self.periods_per_year,
        )
        return BacktestResult(name, equity, asset_returns, positions, perf)
