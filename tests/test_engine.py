"""
Test suite for the backtesting engine.

Run with:  pytest -q
"""

import numpy as np
import pandas as pd
import pytest

from backtester import (
    Backtester,
    MovingAverageCrossover,
    Momentum,
    MeanReversion,
    SignalProcessing,
    sharpe_ratio,
    max_drawdown,
    cagr,
)
from backtester.data import generate_gbm, generate_trending
from backtester.strategies import Strategy


@pytest.fixture
def prices():
    return generate_gbm(n_days=800, seed=123)


# ---------------------------------------------------------------- metrics ----

def test_sharpe_matches_manual():
    r = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 1000))
    manual = np.sqrt(252) * r.mean() / r.std(ddof=1)
    assert sharpe_ratio(r) == pytest.approx(manual, rel=1e-12)


def test_sharpe_zero_vol_is_nan():
    r = pd.Series([0.001] * 100)
    assert np.isnan(sharpe_ratio(r))


def test_max_drawdown_known_curve():
    # Peak 100 -> trough 60 = -40% drawdown, then partial recovery.
    eq = pd.Series([100, 120, 90, 60, 80, 110])
    assert max_drawdown(eq) == pytest.approx(-0.5)  # 120 -> 60


def test_max_drawdown_monotonic_up_is_zero():
    eq = pd.Series([1, 2, 3, 4, 5], dtype=float)
    assert max_drawdown(eq) == pytest.approx(0.0)


def test_cagr_doubling_in_one_year():
    eq = pd.Series(np.linspace(1.0, 2.0, 252))
    assert cagr(eq) == pytest.approx(1.0, rel=0.05)  # ~+100% over ~1 year


# --------------------------------------------------------------- engine ------

def test_no_lookahead_constant_signal_equals_buy_and_hold(prices):
    """An always-long strategy (cost-free) must track buy & hold after the
    one-bar warm-up shift -- proving signals are lagged, not peeking."""
    class AlwaysLong(Strategy):
        name = "always"
        def generate_signals(self, p):
            return pd.Series(1.0, index=p.index)

    bt = Backtester(cost_bps=0.0)
    al = bt.run(AlwaysLong(), prices)
    bh = bt.buy_and_hold(prices)
    # After the first bar they should be identical.
    np.testing.assert_allclose(
        al.equity.iloc[1:].values, bh.equity.iloc[1:].values, rtol=1e-9
    )


def test_costs_reduce_returns(prices):
    cheap = Backtester(cost_bps=0.0).run(MovingAverageCrossover(10, 50), prices)
    pricey = Backtester(cost_bps=50.0).run(MovingAverageCrossover(10, 50), prices)
    assert pricey.equity.iloc[-1] < cheap.equity.iloc[-1]


def test_equity_starts_at_initial_capital(prices):
    bt = Backtester(initial_capital=50_000)
    res = bt.run(Momentum(60), prices)
    # First bar has zero position, so equity is unchanged from capital.
    assert res.equity.iloc[0] == pytest.approx(50_000, rel=1e-6)


def test_flat_strategy_has_flat_equity(prices):
    class Flat(Strategy):
        name = "flat"
        def generate_signals(self, p):
            return pd.Series(0.0, index=p.index)

    res = Backtester(cost_bps=10).run(Flat(), prices)
    assert res.equity.nunique() == 1  # never moves


# -------------------------------------------------------------- strategies ---

@pytest.mark.parametrize("strat", [
    MovingAverageCrossover(20, 100),
    Momentum(90),
    MeanReversion(20, 1.0, 0.25),
    SignalProcessing(0.05, 3),
])
def test_strategy_positions_are_bounded(prices, strat):
    sig = strat.generate_signals(prices)
    assert sig.index.equals(prices.index)
    assert sig.abs().max() <= 1.0 + 1e-9
    assert not sig.isna().any()


def test_causal_dsp_no_lookahead_warning():
    import warnings
    prices = generate_gbm(n_days=300, seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # causal path must NOT warn
        SignalProcessing(zero_phase=False).generate_signals(prices)


def test_zero_phase_dsp_warns():
    prices = generate_gbm(n_days=300, seed=5)
    with pytest.warns(UserWarning):
        SignalProcessing(zero_phase=True).generate_signals(prices)


def test_trend_follower_beats_buy_and_hold_in_regimes():
    """On regime-switching data, a trend follower should side-step the bear and
    end with a shallower drawdown than passive buy & hold."""
    prices = generate_trending(n_days=1500, seed=42)
    bt = Backtester(cost_bps=5)
    ma = bt.run(MovingAverageCrossover(20, 100), prices)
    bh = bt.buy_and_hold(prices)
    assert ma.performance.max_drawdown > bh.performance.max_drawdown  # less negative
