"""A compact backtesting engine for systematic trading strategies."""

from .engine import Backtester, BacktestResult
from .metrics import (
    Performance,
    cagr,
    compute_performance,
    drawdown_series,
    max_drawdown,
    performance_table,
    sharpe_ratio,
    sortino_ratio,
)
from .strategies import (
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    SignalProcessing,
    Strategy,
    default_strategies,
)

__all__ = [
    "Backtester", "BacktestResult",
    "Performance", "cagr", "compute_performance", "drawdown_series",
    "max_drawdown", "performance_table", "sharpe_ratio", "sortino_ratio",
    "MeanReversion", "Momentum", "MovingAverageCrossover", "SignalProcessing",
    "Strategy", "default_strategies",
]
