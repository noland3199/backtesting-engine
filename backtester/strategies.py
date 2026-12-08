"""
Trading strategies.

A strategy's only job is to look at a price history and emit a **target
position** for each bar: a number in roughly [-1, +1] where +1 = fully long,
0 = flat, -1 = fully short. The engine is responsible for turning those target
positions into returns (and for shifting them by one bar to avoid look-ahead
bias), so strategies here can be written naively against the full series.

Included:
    MovingAverageCrossover  -- classic fast/slow MA trend follower
    Momentum                -- time-series momentum on trailing returns
    MeanReversion           -- z-score / Bollinger-style contrarian
    SignalProcessing        -- Butterworth low-pass filter on price, trade the
                               slope of the smoothed signal (a DSP approach)

Add your own by subclassing `Strategy` and implementing `generate_signals`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, lfilter


class Strategy:
    """Base class. Subclasses implement `generate_signals`."""

    name: str = "base"

    def generate_signals(self, prices: pd.DataFrame) -> pd.Series:
        """Return a Series of target positions aligned to ``prices.index``."""
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.name}"


@dataclass
class MovingAverageCrossover(Strategy):
    """Go long when the fast MA is above the slow MA.

    ``allow_short=True`` flips to a short position when fast < slow, giving a
    symmetric trend-following system rather than a long/flat one.
    """

    fast: int = 20
    slow: int = 100
    allow_short: bool = False
    name: str = field(default="MA Crossover")

    def generate_signals(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["close"]
        fast_ma = close.rolling(self.fast, min_periods=self.fast).mean()
        slow_ma = close.rolling(self.slow, min_periods=self.slow).mean()

        signal = pd.Series(0.0, index=close.index)
        signal[fast_ma > slow_ma] = 1.0
        if self.allow_short:
            signal[fast_ma < slow_ma] = -1.0
        return signal.fillna(0.0)


@dataclass
class Momentum(Strategy):
    """Time-series momentum: hold long if the trailing return is positive.

    A small ``threshold`` creates a dead-band to avoid whipsaws around zero.
    """

    lookback: int = 90
    threshold: float = 0.0
    allow_short: bool = False
    name: str = field(default="Momentum")

    def generate_signals(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["close"]
        trailing = close.pct_change(self.lookback)

        signal = pd.Series(0.0, index=close.index)
        signal[trailing > self.threshold] = 1.0
        if self.allow_short:
            signal[trailing < -self.threshold] = -1.0
        return signal.fillna(0.0)


@dataclass
class MeanReversion(Strategy):
    """Bollinger-style contrarian on the z-score of price vs a rolling mean.

    Enter long when price is ``entry_z`` std below its mean, short when
    ``entry_z`` above, and exit back toward flat once the z-score reverts inside
    ``exit_z``. State is carried forward so positions persist until the exit
    band is crossed (a proper reversion trade, not a per-bar snapshot).
    """

    window: int = 20
    entry_z: float = 1.0
    exit_z: float = 0.25
    allow_short: bool = True
    name: str = field(default="Mean Reversion")

    def generate_signals(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["close"]
        mean = close.rolling(self.window, min_periods=self.window).mean()
        std = close.rolling(self.window, min_periods=self.window).std()
        z = (close - mean) / std.replace(0.0, np.nan)

        signal = np.zeros(len(close))
        pos = 0.0
        z_vals = z.to_numpy()
        for i, zi in enumerate(z_vals):
            if np.isnan(zi):
                signal[i] = 0.0
                continue
            if pos == 0.0:
                if zi <= -self.entry_z:
                    pos = 1.0
                elif zi >= self.entry_z and self.allow_short:
                    pos = -1.0
            elif pos > 0.0 and zi >= -self.exit_z:
                pos = 0.0
            elif pos < 0.0 and zi <= self.exit_z:
                pos = 0.0
            signal[i] = pos
        return pd.Series(signal, index=close.index)


@dataclass
class SignalProcessing(Strategy):
    """DSP trend filter: low-pass the price, trade the slope of the smooth line.

    A Butterworth low-pass filter strips high-frequency noise from the log
    price. When the filtered trend is rising we go long; when falling, flat (or
    short). ``cutoff`` is the normalised cutoff frequency in (0, 1): lower =
    smoother/slower, higher = more responsive/noisier.

    Causality matters a lot here
    ----------------------------
    * ``zero_phase=False`` (the default) uses ``lfilter`` -- a **causal**,
      forward-only filter -- and a backward-difference slope. The filtered value
      and slope at bar *t* depend only on prices up to and including *t*, so
      combined with the engine's one-bar shift this is realistic and free of
      look-ahead. It lags, as any real filter must.

    * ``zero_phase=True`` uses ``filtfilt`` (forward-and-backward). It has no
      phase lag, but that is precisely because it reads *future* prices. This
      **introduces look-ahead bias** and will flatter the backtest. It is
      offered only for signal-visualisation / research, never for a result you'd
      trust. A warning is emitted if you enable it.
    """

    cutoff: float = 0.05
    order: int = 3
    allow_short: bool = False
    zero_phase: bool = False
    name: str = field(default="Signal Processing")

    def generate_signals(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["close"]
        log_price = np.log(close.to_numpy())

        b, a = butter(self.order, self.cutoff, btype="low")

        if self.zero_phase:
            import warnings
            warnings.warn(
                "SignalProcessing(zero_phase=True) uses a non-causal filter "
                "(filtfilt) and therefore look-ahead bias. Results are not "
                "realistic; use for visualisation only.",
                stacklevel=2,
            )
            padlen = 3 * max(len(a), len(b))
            if len(log_price) <= padlen:
                return pd.Series(0.0, index=close.index)
            smoothed = filtfilt(b, a, log_price)
            # centred difference (also peeks one step ahead) -- fine for viz.
            slope = np.gradient(smoothed)
        else:
            # Causal: forward-only filtering + backward-difference slope.
            smoothed = lfilter(b, a, log_price)
            slope = np.empty_like(smoothed)
            slope[0] = 0.0
            slope[1:] = np.diff(smoothed)
            # The IIR filter needs a few bars to settle; stay flat during warm-up.
            warmup = max(self.order * 3, 5)
            slope[:warmup] = 0.0

        signal = np.where(slope > 0, 1.0, 0.0)
        if self.allow_short:
            signal = np.where(slope < 0, -1.0, signal)
        return pd.Series(signal, index=close.index)


# A convenient default line-up for demos and sweeps.
def default_strategies() -> list[Strategy]:
    return [
        MovingAverageCrossover(fast=20, slow=100),
        Momentum(lookback=90),
        MeanReversion(window=20, entry_z=1.0, exit_z=0.25),
        SignalProcessing(cutoff=0.05, order=3),
    ]
