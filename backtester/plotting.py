"""
Plotting helpers: equity-curve overlays and an underwater (drawdown) chart.

Uses a non-interactive Matplotlib backend so it works headless (servers, CI).
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless-safe; must precede pyplot import
import matplotlib.pyplot as plt
import pandas as pd

from .engine import BacktestResult
from .metrics import drawdown_series


def plot_equity_curves(
    results: dict[str, BacktestResult],
    benchmark: BacktestResult | None = None,
    title: str = "Strategy Equity Curves",
    logy: bool = False,
    path: str | None = None,
):
    """Overlay normalised equity curves plus an underwater drawdown panel.

    Returns the Matplotlib Figure. If ``path`` is given the figure is also
    written to disk (PNG inferred from the extension).
    """
    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    for name, res in results.items():
        ax_eq.plot(res.equity_normalised.index, res.equity_normalised.values,
                   label=name, linewidth=1.5)

    if benchmark is not None:
        ax_eq.plot(
            benchmark.equity_normalised.index,
            benchmark.equity_normalised.values,
            label=benchmark.name, linewidth=1.5, linestyle="--",
            color="black", alpha=0.7,
        )

    ax_eq.set_ylabel("Growth of $1")
    ax_eq.set_title(title)
    ax_eq.legend(loc="upper left", fontsize=9, ncol=2)
    ax_eq.grid(True, alpha=0.3)
    if logy:
        ax_eq.set_yscale("log")

    # Underwater plot for the best (highest-Sharpe) strategy, for readability.
    best_name = max(results, key=lambda n: (results[n].performance.sharpe
                                            if results[n].performance.sharpe == results[n].performance.sharpe
                                            else float("-inf")))
    dd = drawdown_series(results[best_name].equity)
    ax_dd.fill_between(dd.index, dd.values * 100, 0.0, color="crimson", alpha=0.35)
    ax_dd.set_ylabel("Drawdown %")
    ax_dd.set_xlabel("Date")
    ax_dd.set_title(f"Underwater curve — {best_name}", fontsize=10)
    ax_dd.grid(True, alpha=0.3)

    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def plot_single(result: BacktestResult, path: str | None = None):
    """Equity curve + drawdown for a single strategy."""
    return plot_equity_curves({result.name: result}, title=result.name, path=path)
