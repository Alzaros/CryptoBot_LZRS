"""Strategy and backtest tests. No network access.

Run with: python -m pytest
"""

import numpy as np
import pandas as pd
import pytest

from bot.backtest import run_backtest, run_backtest_weights
from bot.config import Config, timeframe_to_hours
from bot.rotation import RotationStrategy
from bot.strategy import CASH, JumpStrategy
from bot.synthetic import synthetic_prices

COINS = ["BTC", "ETH", "SOL"]


def make_cfg(**strategy) -> Config:
    base = {"ratio_ema_hours": 2, "jump_margin": 0.0, "min_hold_hours": 0, "safe_mode": False}
    base.update(strategy)
    return Config(coins=COINS, timeframe="1h", strategy=base, costs={"fee_rate": 0.0, "slippage": 0.0})


def frame(rows) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="1h", tz="UTC")
    return pd.DataFrame(rows, idx, COINS, dtype=float)


# --- Config -----------------------------------------------------------------
def test_timeframe_conversion():
    assert timeframe_to_hours("30m") == 0.5
    assert timeframe_to_hours("4h") == 4
    with pytest.raises(ValueError):
        timeframe_to_hours("3x")


def test_config_rejects_bad_coin_lists():
    with pytest.raises(ValueError):
        Config(coins=[])
    with pytest.raises(ValueError):
        Config(coins=["BTC", "BTC"])


# --- Jump strategy ----------------------------------------------------------
def test_buys_cheapest_coin_from_cash():
    s = JumpStrategy(make_cfg())
    for _ in range(5):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([100.0, 100.0, 90.0]))  # SOL drops -> cheapest
    assert s.decide(CASH, np.inf).target == 2


def test_jumps_only_when_advantage_beats_costs():
    s = JumpStrategy(make_cfg(jump_margin=0.05))
    for _ in range(5):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([100.0, 98.0, 100.0]))  # ETH 2% cheaper: not enough
    assert s.decide(0, np.inf).target == 0
    s.on_bar(np.array([100.0, 80.0, 100.0]))  # ETH much cheaper: jump
    assert s.decide(0, np.inf).target == 1


def test_min_hold_blocks_jump():
    s = JumpStrategy(make_cfg(min_hold_hours=3))
    for _ in range(5):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([100.0, 50.0, 100.0]))
    assert s.decide(0, bars_since_trade=1).target == 0
    assert s.decide(0, bars_since_trade=3).target == 1


def test_safe_mode_goes_to_cash_on_crash():
    s = JumpStrategy(make_cfg(safe_mode=True, market_ema_hours=10, safe_exit_below=0.05))
    for _ in range(12):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([70.0, 70.0, 70.0]))
    d = s.decide(0, np.inf)
    assert d.target is CASH and "safe mode" in d.reason


def test_momentum_mode_buys_strongest_coin():
    s = JumpStrategy(make_cfg(mode="momentum"))
    for _ in range(5):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([100.0, 120.0, 100.0]))  # ETH rallies -> strongest
    assert s.decide(CASH, np.inf).target == 1


def test_coin_scope_safe_mode_sells_falling_coin_and_keeps_others_eligible():
    cfg = make_cfg(mode="momentum", safe_mode=True, safe_scope="coin", market_ema_hours=10,
                   safe_exit_below=0.05, safe_reenter_above=0.0)
    s = JumpStrategy(cfg)
    for _ in range(12):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([70.0, 101.0, 100.0]))  # only BTC crashes
    assert s.decide(0, 0).target is CASH  # BTC is dropped even during the minimum hold
    assert s.decide(CASH, np.inf).target == 1  # ETH: green light and strongest


# --- Jump backtest ----------------------------------------------------------
def test_flat_prices_without_fees_keep_capital():
    rows = [[100, 50, 10]] * 50
    r = run_backtest(make_cfg(), frame(rows), frame(rows))
    assert r.equity.iloc[-1] == pytest.approx(1000)


def test_fees_are_charged():
    rows = [[100, 50, 10]] * 50
    cfg = make_cfg()
    cfg.costs.fee_rate = 0.01
    r = run_backtest(cfg, frame(rows), frame(rows))
    assert len(r.trades) == 1  # a single initial buy
    assert r.equity.iloc[-1] == pytest.approx(1000 * 0.99)


def test_orders_fill_at_next_open_not_current_close():
    """No cheating: a decision taken at close t is filled at open t+1."""
    closes = frame([[100, 100, 100]] * 5 + [[100, 100, 50]] + [[100, 100, 60]] * 5)
    opens = closes.shift(1).fillna(closes.iloc[0])
    opens.iloc[6, 2] = 55  # next bar opens at a different price than the close
    r = run_backtest(make_cfg(), opens, closes)
    sol_buys = [t for t in r.trades if t.coin == "SOL" and t.side == "buy"]
    assert sol_buys and sol_buys[0].price == 55
    assert sol_buys[0].time == closes.index[6]


def test_drawdown_guard_halts_bot():
    cfg = make_cfg()
    cfg.risk.max_drawdown = 0.2
    rows = [[100, 100, 100]] * 5 + [[50, 50, 50]] * 5 + [[200, 200, 200]] * 5
    r = run_backtest(cfg, frame(rows), frame(rows))
    assert r.halted_at is not None
    assert r.trades[-1].side == "sell"
    assert r.equity.iloc[-1] < 1000  # did not ride the rebound: bot halted


def test_jumps_respect_min_hold():
    cfg = Config(coins=COINS, strategy={"min_hold_hours": 12, "jump_margin": 0.0, "safe_mode": False})
    o, c = synthetic_prices(COINS, days=120)
    r = run_backtest(cfg, o, c)
    buys = [t.time for t in r.trades if t.side == "buy"]
    gaps = [(b - a).total_seconds() / 3600 for a, b in zip(buys, buys[1:])]
    assert gaps and min(gaps) >= 12


def test_direct_pair_jump_costs_one_order():
    rows = [[100, 100, 100]] * 5 + [[100, 50, 100]] * 4
    results = {}
    for direct in ([], ["BTC"]):
        cfg = make_cfg()
        cfg.costs = cfg.costs.model_copy(update={"fee_rate": 0.01, "slippage": 0.0, "direct_slippage": 0.0,
                                                 "direct_pairs": direct})
        results[bool(direct)] = run_backtest(cfg, frame(rows), frame(rows))
    assert any(t.side == "swap" for t in results[True].trades)
    assert not any(t.side == "swap" for t in results[False].trades)
    assert results[True].equity.iloc[-1] > results[False].equity.iloc[-1]


def test_daily_decisions_only_at_midnight_close():
    cfg = make_cfg(decision_every_hours=24)
    rows = [[100, 100, 100]] * 60 + [[100, 50, 100]] * 30
    r = run_backtest(cfg, frame(rows), frame(rows))
    # Orders fill at the open right after a midnight close -> at 00:00.
    assert r.trades and all(t.time.hour == 0 for t in r.trades)


def test_single_coin_trend_follower():
    cfg = Config(coins=["BTC"], timeframe="1h", costs={"fee_rate": 0, "slippage": 0},
                 strategy={"mode": "momentum", "safe_scope": "coin", "market_ema_hours": 10,
                           "ratio_ema_hours": 2, "safe_exit_below": 0.05, "safe_reenter_above": 0.0})
    idx = pd.date_range("2024-01-01", periods=40, freq="1h", tz="UTC")
    df = pd.DataFrame({"BTC": [100] * 12 + [110] * 8 + [60] * 20}, index=idx, dtype=float)
    r = run_backtest(cfg, df, df)
    assert r.trades[-1].side == "sell"  # moved to EUR during the crash


def test_synthetic_run_smoke():
    o, c = synthetic_prices(COINS, days=60)
    r = run_backtest(Config(coins=COINS), o, c)
    assert len(r.equity) == len(c)
    assert "Hold BTC" in r.benchmarks
    assert np.isfinite(r.equity).all()


def test_yearly_returns_chain_to_total():
    o, c = synthetic_prices(COINS, days=800)
    r = run_backtest(Config(coins=COINS), o, c)
    total = (1 + r.yearly()["Strategy"]).prod() - 1
    assert total == pytest.approx(r.equity.iloc[-1] / r.equity.iloc[0] - 1)


# --- Ensemble strategy ------------------------------------------------------
def ens_cfg(**ens):
    base = {"horizons_days": [0.1, 0.2], "decision_every_hours": 1, "rebalance_threshold": 0.1}
    base.update(ens)
    return Config(coins=COINS, timeframe="1h", strategy_type="ensemble", ensemble=base,
                  costs={"fee_rate": 0.0, "slippage": 0.0})


def test_ensemble_goes_partially_in_and_out():
    up = [[100 + i] * 3 for i in range(20)]
    down = [[120 - 3 * i] * 3 for i in range(20)]
    df = frame(up + down)
    r = run_backtest_weights(ens_cfg(), df, df)
    assert any(t.side == "buy" for t in r.trades) and r.trades[-1].side == "sell"


def test_ensemble_flat_market_no_fees_keeps_capital():
    rows = [[100, 50, 10]] * 50
    r = run_backtest_weights(ens_cfg(), frame(rows), frame(rows))
    assert r.equity.iloc[-1] == pytest.approx(1000)


def test_ensemble_fees_reduce_equity():
    df = frame([[100 * 1.01 ** i] * 3 for i in range(40)])
    free = run_backtest_weights(ens_cfg(), df, df)
    cfg = ens_cfg()
    cfg.costs.fee_rate = 0.01
    paid = run_backtest_weights(cfg, df, df)
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]


# --- Rotation strategy ------------------------------------------------------
def rot_cfg(**rot):
    base = {"lookback_days": [0.1], "top_n": 1, "trend_days": 0.2, "decision_every_hours": 1,
            "rebalance_threshold": 0.1}
    base.update(rot)
    return Config(coins=COINS, timeframe="1h", strategy_type="rotation", rotation=base,
                  costs={"fee_rate": 0.0, "slippage": 0.0})


def test_rotation_picks_strongest_coin():
    s = RotationStrategy(rot_cfg())
    for i in range(10):
        s.on_bar(np.array([100.0, 100.0 * 1.05 ** i, 100.0 * 1.01 ** i]))
    w, reason = s.target_weights()
    assert w.tolist() == [0.0, 1.0, 0.0] and "ETH" in reason


def test_rotation_all_cash_in_bear_market():
    s = RotationStrategy(rot_cfg(top_n=2))
    for i in range(10):
        s.on_bar(np.array([100.0 * 0.97 ** i] * 3))
    w, _ = s.target_weights()
    assert w.sum() == 0


def test_rotation_backtest_switches_leader():
    up_eth = [[100, 100 * 1.03 ** i, 100] for i in range(15)]
    last = up_eth[-1][1]
    up_sol = [[100, last * 0.97 ** i, 100 * 1.04 ** (i + 1)] for i in range(15)]
    df = frame(up_eth + up_sol)
    r = run_backtest_weights(rot_cfg(), df, df)
    bought = [t.coin for t in r.trades if t.side == "buy"]
    assert "ETH" in bought and "SOL" in bought


def test_ensemble_btc_filter_blocks_altcoins_when_btc_is_weak():
    from bot.ensemble import EnsembleStrategy

    cfg = ens_cfg(btc_filter=True)
    s = EnsembleStrategy(cfg)
    for i in range(10):
        s.on_bar(np.array([100.0 * 0.98 ** i, 100.0 * 1.03 ** i, 100.0 * 1.03 ** i]))  # BTC down, alts up
    w, reason = s.target_weights()
    assert w.sum() == 0 and "BTC filter" in reason


def test_ensemble_exposure_multiplies_weights_without_leverage():
    from bot.ensemble import EnsembleStrategy

    def weights(**kw):
        s = EnsembleStrategy(ens_cfg(**kw))
        for i in range(10):
            s.on_bar(np.array([100.0 * 1.03 ** i, 100.0 * 1.03 ** i, 100.0 * 0.98 ** i]))  # BTC, ETH up; SOL down
        return s.target_weights()[0]

    base, x2, x5 = weights(), weights(exposure=2.0), weights(exposure=5.0)
    assert base[:2] == pytest.approx([1 / 3, 1 / 3]) and base[2] == 0
    assert x2[:2] == pytest.approx([2 / 3 * 0.75, 2 / 3 * 0.75]) and x2.sum() == pytest.approx(1)
    assert x5.sum() == pytest.approx(1) and x5[2] == 0


def test_rotation_trailing_stop_sells_between_decisions():
    # Weekly decisions, so only the stop can sell ETH mid-week.
    cfg = rot_cfg(trailing_stop=0.10, decision_every_hours=168)
    s = RotationStrategy(cfg)
    t0 = pd.Timestamp("2024-01-03 23:00", tz="UTC")  # bar closing at a weekly boundary (Thu 00:00)
    for i in range(10):
        s.on_bar(np.array([100.0, 100.0 * 1.05 ** i, 100.0]), t0 - pd.Timedelta(hours=9 - i), 1)
    assert s.is_decision_bar
    w, _ = s.target_weights()
    assert w.tolist() == [0.0, 1.0, 0.0]
    peak = 100.0 * 1.05 ** 9
    s.on_bar(np.array([100.0, peak * 0.95, 100.0]), t0 + pd.Timedelta(hours=1), 1)
    assert not s.is_decision_bar  # -5%: no stop
    s.on_bar(np.array([100.0, peak * 0.85, 100.0]), t0 + pd.Timedelta(hours=2), 1)
    assert s.is_decision_bar and s.stop_only
    w, reason = s.target_weights()
    assert w.sum() == 0 and "trailing stop" in reason


def test_curve_stats_basic():
    from bot.backtest import curve_stats
    idx = pd.date_range("2024-01-01", periods=366, freq="1D", tz="UTC")
    curve = pd.Series(np.linspace(100, 200, 366), idx)
    curve.iloc[100:150] = curve.iloc[99] * 0.9  # a 50-day dip
    st = curve_stats(curve)
    assert st["return"] == pytest.approx(1.0)
    assert st["max_drawdown"] == pytest.approx(-0.1, abs=1e-6)
    assert st["dd_days"] >= 50 and st["sharpe"] > 0 and st["calmar"] > 0


def test_walk_forward_picks_best_on_train_and_chains_test():
    from scripts.walk_forward import walk_forward
    idx = pd.date_range("2022-01-01", "2024-12-31", freq="1D", tz="UTC")
    good = pd.Series(np.linspace(1, 3, len(idx)), idx)
    bad = pd.Series(np.linspace(1, 0.5, len(idx)), idx)
    oos, choices = walk_forward({"good": good, "bad": bad}, train_months=12, test_months=6)
    assert set(choices["picked"]) == {"good"}
    start = oos.index[0]
    assert oos.iloc[-1] / oos.iloc[0] == pytest.approx(good.iloc[-1] / good.loc[start])


def test_backtest_emergency_exit_sells_only_the_crashing_coin():
    cfg = Config(coins=COINS, timeframe="1h", strategy_type="ensemble",
                 ensemble={"horizons_days": [0.1, 0.2], "decision_every_hours": 168, "rebalance_threshold": 0.05},
                 risk={"max_drawdown": 0.9, "emergency_drop": 0.2, "emergency_cooldown_hours": 48},
                 costs={"fee_rate": 0.0, "slippage": 0.0})
    rows = [[100 * 1.01 ** i] * 3 for i in range(20)]
    top = rows[-1][0]
    rows += [[top * (1 - 0.05 * k), top, top] for k in range(1, 6)]  # BTC -25% in 5 h
    rows += [[top * 0.75, top, top]] * 10
    df = frame(rows)
    df.index = pd.date_range("2024-01-03 23:00", periods=len(rows), freq="1h", tz="UTC") - pd.Timedelta(hours=19)
    r = run_backtest_weights(cfg, df, df)
    assert r.emergency_exits == 1
    sells = [t for t in r.trades if t.side == "sell"]
    assert sells and {t.coin for t in sells} == {"BTC"} and "emergency" in sells[0].reason
