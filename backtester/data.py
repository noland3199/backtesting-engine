"""
Data ingestion for the backtesting engine.

Two sources are supported out of the box:

1. `load_csv`     -- read historical OHLCV data from a CSV file. The expected
                     schema matches what you get from most public data providers
                     (e.g. a yfinance / Stooq export): a Date column plus
                     Open, High, Low, Close and optionally Adj Close / Volume.

2. `generate_gbm` -- generate synthetic price data with a geometric Brownian
                     motion model. This lets the whole engine run with zero
                     external dependencies or network access, which is handy for
                     development, testing and demos.

Every loader returns a tidy `pandas.DataFrame` indexed by a `DatetimeIndex`
with at least a `close` column. Column names are lower-cased and normalised so
the rest of the engine never has to worry about provider-specific casing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Column names the engine relies on internally.
_CANONICAL = {
    "date": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "adj close": "adj_close",
    "adj_close": "adj_close",
    "adjclose": "adj_close",
    "volume": "volume",
}


def _normalise(df: pd.DataFrame, use_adjusted: bool = True) -> pd.DataFrame:
    """Lower-case/rename columns, set a DatetimeIndex, and pick a close series.

    If ``use_adjusted`` is True and an adjusted-close column exists, it is
    promoted to ``close`` so that dividends / splits are handled correctly.
    """
    df = df.rename(columns={c: _CANONICAL.get(str(c).strip().lower(), str(c).strip().lower())
                            for c in df.columns})

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    else:
        df.index = pd.to_datetime(df.index)

    df = df.sort_index()

    if use_adjusted and "adj_close" in df.columns:
        df["close"] = df["adj_close"]

    if "close" not in df.columns:
        raise ValueError(
            "No 'close' (or 'adj close') column found. Columns present: "
            f"{list(df.columns)}"
        )

    df = df[~df.index.duplicated(keep="last")]
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    return df


def load_csv(path: str, use_adjusted: bool = True) -> pd.DataFrame:
    """Load historical OHLCV data from a CSV file.

    Parameters
    ----------
    path : str
        Path to the CSV. Must contain a date column and a close (or adj close).
    use_adjusted : bool
        Prefer the adjusted close if available.
    """
    raw = pd.read_csv(path)
    return _normalise(raw, use_adjusted=use_adjusted)


def generate_gbm(
    n_days: int = 1_500,
    start: str = "2016-01-01",
    s0: float = 100.0,
    mu: float = 0.08,
    sigma: float = 0.20,
    seed: int | None = 42,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Generate a synthetic daily price series via geometric Brownian motion.

    The drift ``mu`` and volatility ``sigma`` are annualised. Returns a DataFrame
    with open/high/low/close/volume columns so it is a drop-in replacement for a
    real data feed.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / trading_days

    # Daily log-returns: (mu - 0.5 sigma^2) dt + sigma sqrt(dt) Z
    shocks = rng.standard_normal(n_days)
    log_ret = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * shocks
    close = s0 * np.exp(np.cumsum(log_ret))

    dates = pd.bdate_range(start=start, periods=n_days)

    # Fabricate a plausible OHLC band around the close.
    intraday = np.abs(rng.standard_normal(n_days)) * sigma * np.sqrt(dt) * close
    open_ = np.empty(n_days)
    open_[0] = s0
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) + intraday * 0.5
    low = np.minimum(open_, close) - intraday * 0.5
    volume = rng.integers(1_000_000, 5_000_000, size=n_days)

    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )


def generate_trending(
    n_days: int = 1_500,
    start: str = "2016-01-01",
    s0: float = 100.0,
    bull_mu: float = 0.28,
    bear_mu: float = -0.45,
    bull_sigma: float = 0.14,
    bear_sigma: float = 0.28,
    avg_bull_days: int = 130,
    avg_bear_days: int = 45,
    seed: int | None = 42,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Synthetic prices with **persistent bull/bear regimes** (Markov switching).

    Modelled after real equity behaviour: bull regimes are longer and calmer
    (``avg_bull_days``, ``bull_sigma``) while bear regimes are shorter and more
    violent (``avg_bear_days``, ``bear_sigma``). The net drift is mildly upward
    with occasional sharp corrections -- exactly the setting where trend
    following earns its keep by side-stepping the crashes. This lets the engine
    demonstrably *reward signal when signal exists*, rather than only confirming
    that a pure random walk is unbeatable.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / trading_days

    state = 1  # start bull
    log_ret = np.empty(n_days)
    eps = rng.standard_normal(n_days)
    for t in range(n_days):
        p_switch = 1.0 / (avg_bull_days if state > 0 else avg_bear_days)
        if rng.random() < p_switch:
            state = -state
        if state > 0:
            mu, sig = bull_mu, bull_sigma
        else:
            mu, sig = bear_mu, bear_sigma
        vol = sig * np.sqrt(dt)
        drift = (mu - 0.5 * sig ** 2) * dt
        log_ret[t] = drift + vol * eps[t]

    sigma = 0.5 * (bull_sigma + bear_sigma)  # for the intraday band below
    vol = sigma * np.sqrt(dt)

    close = s0 * np.exp(np.cumsum(log_ret))
    dates = pd.bdate_range(start=start, periods=n_days)

    intraday = np.abs(rng.standard_normal(n_days)) * vol * close
    open_ = np.empty(n_days)
    open_[0] = s0
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) + intraday * 0.5
    low = np.minimum(open_, close) - intraday * 0.5
    volume = rng.integers(1_000_000, 5_000_000, size=n_days)

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.DatetimeIndex(dates, name="date"),
    )


def generate_universe(
    tickers: list[str],
    n_days: int = 1_500,
    seed: int | None = 7,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """Generate a dict of synthetic price frames, one per ticker.

    Each ticker gets slightly different drift/vol so strategies have variety to
    work with. Useful for portfolio-level or cross-sectional experiments.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, pd.DataFrame] = {}
    for i, tk in enumerate(tickers):
        mu = rng.uniform(0.02, 0.15)
        sigma = rng.uniform(0.12, 0.35)
        out[tk] = generate_gbm(
            n_days=n_days, mu=mu, sigma=sigma, seed=None if seed is None else seed + i, **kwargs
        )
    return out
