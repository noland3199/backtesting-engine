"""
Performance and risk metrics computed from a strategy's per-bar returns and
equity curve.

All annualised figures use ``periods_per_year`` (252 for daily data). The
risk-free rate is annualised and converted to a per-period rate internally.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass
class Performance:
    total_return: float          # cumulative return over the whole test
    cagr: float                  # compound annual growth rate
    ann_volatility: float        # annualised standard deviation of returns
    sharpe: float                # annualised Sharpe ratio
    sortino: float               # annualised Sortino ratio (downside dev)
    max_drawdown: float          # most negative peak-to-trough (<= 0)
    calmar: float                # CAGR / |max drawdown|
    win_rate: float              # fraction of bars with positive return
    exposure: float              # fraction of bars with a non-zero position
    n_trades: int                # number of position changes (round-turns)

    def as_dict(self) -> dict:
        return asdict(self)


def _to_returns(returns: pd.Series) -> pd.Series:
    return pd.Series(returns).dropna().astype(float)


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0,
                 periods_per_year: int = 252) -> float:
    """Annualised Sharpe ratio.

    ``risk_free`` is an *annual* rate; it is converted to per-period before
    subtracting from the return stream.
    """
    r = _to_returns(returns)
    if r.empty:
        return float("nan")
    rf_per = risk_free / periods_per_year
    excess = r - rf_per
    sd = excess.std(ddof=1)
    # `sd == 0` is unreliable for a constant series (floating-point leaves a
    # ~1e-19 residue), so treat any dispersion far below real return scales as
    # "no variation" and return NaN rather than an exploding ratio.
    if not np.isfinite(sd) or sd < 1e-12:
        return float("nan")
    return np.sqrt(periods_per_year) * excess.mean() / sd


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0,
                  periods_per_year: int = 252) -> float:
    """Annualised Sortino ratio -- like Sharpe but only penalises downside vol."""
    r = _to_returns(returns)
    if r.empty:
        return float("nan")
    rf_per = risk_free / periods_per_year
    excess = r - rf_per
    downside = excess[excess < 0]
    dd = np.sqrt((downside ** 2).mean()) if len(downside) else 0.0
    if not np.isfinite(dd) or dd < 1e-12:
        return float("nan")
    return np.sqrt(periods_per_year) * excess.mean() / dd


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline of an equity curve. Returns a value <= 0."""
    eq = pd.Series(equity).astype(float)
    if eq.empty:
        return float("nan")
    running_peak = eq.cummax()
    drawdown = eq / running_peak - 1.0
    return float(drawdown.min())


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Full underwater curve (drawdown at every point), for plotting."""
    eq = pd.Series(equity).astype(float)
    return eq / eq.cummax() - 1.0


def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    """Compound annual growth rate implied by an equity curve."""
    eq = pd.Series(equity).astype(float).dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return float("nan")
    total_growth = eq.iloc[-1] / eq.iloc[0]
    years = len(eq) / periods_per_year
    if years <= 0 or total_growth <= 0:
        return float("nan")
    return total_growth ** (1.0 / years) - 1.0


def compute_performance(
    returns: pd.Series,
    equity: pd.Series,
    positions: pd.Series | None = None,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
) -> Performance:
    """Bundle all metrics into a single `Performance` record."""
    r = _to_returns(returns)
    eq = pd.Series(equity).astype(float)

    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) >= 2 else float("nan")
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year)) if len(r) > 1 else float("nan")
    win_rate = float((r > 0).mean()) if len(r) else float("nan")

    if positions is not None:
        pos = pd.Series(positions).fillna(0.0)
        exposure = float((pos != 0).mean())
        n_trades = int((pos.diff().fillna(pos.iloc[0]) != 0).sum())
    else:
        exposure = float("nan")
        n_trades = -1

    mdd = max_drawdown(eq)
    cg = cagr(eq, periods_per_year)
    calmar = float(cg / abs(mdd)) if mdd not in (0, None) and not np.isnan(mdd) and mdd != 0 else float("nan")

    return Performance(
        total_return=total_return,
        cagr=cg,
        ann_volatility=ann_vol,
        sharpe=sharpe_ratio(r, risk_free, periods_per_year),
        sortino=sortino_ratio(r, risk_free, periods_per_year),
        max_drawdown=mdd,
        calmar=calmar,
        win_rate=win_rate,
        exposure=exposure,
        n_trades=n_trades,
    )


def performance_table(results: dict[str, Performance]) -> pd.DataFrame:
    """Turn a {name: Performance} mapping into a tidy, readable DataFrame."""
    rows = {name: perf.as_dict() for name, perf in results.items()}
    df = pd.DataFrame(rows).T
    pct_cols = ["total_return", "cagr", "ann_volatility", "max_drawdown",
                "win_rate", "exposure"]
    for c in pct_cols:
        if c in df.columns:
            df[c] = (df[c] * 100).round(2)
    for c in ["sharpe", "sortino", "calmar"]:
        if c in df.columns:
            df[c] = df[c].round(2)
    if "n_trades" in df.columns:
        df["n_trades"] = df["n_trades"].astype(int)
    df = df.rename(columns={
        "total_return": "total_return_%",
        "cagr": "cagr_%",
        "ann_volatility": "ann_vol_%",
        "max_drawdown": "max_dd_%",
        "win_rate": "win_rate_%",
        "exposure": "exposure_%",
    })
    return df
