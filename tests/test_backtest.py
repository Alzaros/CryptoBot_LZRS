"""Tests de la stratégie et du backtest. Aucun accès réseau.

Lancer : python -m pytest
"""

import numpy as np
import pandas as pd
import pytest

from bot.backtest import run_backtest
from bot.config import Config, timeframe_to_hours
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


# --- Config ---------------------------------------------------------------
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


# --- Stratégie ------------------------------------------------------------
def test_buys_cheapest_coin_from_cash():
    s = JumpStrategy(make_cfg())
    for _ in range(5):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([100.0, 100.0, 90.0]))  # SOL chute -> la moins chère
    assert s.decide(CASH, np.inf).target == 2


def test_jumps_only_when_advantage_beats_costs():
    cfg = make_cfg(jump_margin=0.05)
    s = JumpStrategy(cfg)
    for _ in range(5):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([100.0, 98.0, 100.0]))  # ETH 2 % moins chère : pas assez
    assert s.decide(0, np.inf).target == 0
    s.on_bar(np.array([100.0, 80.0, 100.0]))  # ETH beaucoup moins chère : saut
    assert s.decide(0, np.inf).target == 1


def test_min_hold_blocks_jump():
    s = JumpStrategy(make_cfg(min_hold_hours=3))
    for _ in range(5):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([100.0, 50.0, 100.0]))
    assert s.decide(0, bars_since_trade=1).target == 0
    assert s.decide(0, bars_since_trade=3).target == 1


def test_safe_mode_goes_to_cash_on_crash():
    cfg = make_cfg(safe_mode=True, market_ema_hours=10, safe_exit_below=0.05)
    s = JumpStrategy(cfg)
    for _ in range(12):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([70.0, 70.0, 70.0]))
    d = s.decide(0, np.inf)
    assert d.target is CASH and "refuge" in d.reason


# --- Backtest -------------------------------------------------------------
def test_flat_prices_without_fees_keep_capital():
    rows = [[100, 50, 10]] * 50
    r = run_backtest(make_cfg(), frame(rows), frame(rows))
    assert r.equity.iloc[-1] == pytest.approx(200)


def test_fees_are_charged():
    rows = [[100, 50, 10]] * 50
    cfg = make_cfg()
    cfg.costs.fee_rate = 0.01
    r = run_backtest(cfg, frame(rows), frame(rows))
    assert len(r.trades) == 1  # un seul achat initial
    assert r.equity.iloc[-1] == pytest.approx(200 * 0.99)


def test_orders_fill_at_next_open_not_current_close():
    """Pas de triche : la décision prise à la clôture t s'exécute à l'ouverture t+1."""
    closes = frame([[100, 100, 100]] * 5 + [[100, 100, 50]] + [[100, 100, 60]] * 5)
    opens = closes.shift(1).fillna(closes.iloc[0])
    opens.iloc[6, 2] = 55  # ouverture de la bougie suivante différente de la clôture
    r = run_backtest(make_cfg(), opens, closes)
    sol_buys = [t for t in r.trades if t.coin == "SOL" and t.side == "buy"]
    assert sol_buys and sol_buys[0].price == 55
    assert sol_buys[0].time == closes.index[6]


def test_kill_switch_halts_bot():
    cfg = make_cfg()
    cfg.risk.max_drawdown = 0.2
    rows = [[100, 100, 100]] * 5 + [[50, 50, 50]] * 5 + [[200, 200, 200]] * 5
    r = run_backtest(cfg, frame(rows), frame(rows))
    assert r.halted_at is not None
    assert r.trades[-1].side == "sell"
    assert r.equity.iloc[-1] < 200  # n'a pas profité de la remontée : bot arrêté


def test_synthetic_run_smoke():
    cfg = Config(coins=COINS)
    o, c = synthetic_prices(COINS, days=60)
    r = run_backtest(cfg, o, c)
    assert len(r.equity) == len(c)
    assert "Garder du BTC" in r.benchmarks
    assert np.isfinite(r.equity).all()


def test_momentum_mode_buys_strongest_coin():
    s = JumpStrategy(make_cfg(mode="momentum"))
    for _ in range(5):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([100.0, 120.0, 100.0]))  # ETH s'envole -> la plus forte
    assert s.decide(CASH, np.inf).target == 1


def test_yearly_returns_chain_to_total():
    o, c = synthetic_prices(COINS, days=800)
    r = run_backtest(Config(coins=COINS), o, c)
    total = (1 + r.yearly()["Stratégie"]).prod() - 1
    assert total == pytest.approx(r.equity.iloc[-1] / r.equity.iloc[0] - 1)


def test_jumps_respect_min_hold():
    cfg = Config(coins=COINS, strategy={"min_hold_hours": 12, "jump_margin": 0.0, "safe_mode": False})
    o, c = synthetic_prices(COINS, days=120)
    r = run_backtest(cfg, o, c)
    buys = [t.time for t in r.trades if t.side == "buy"]
    gaps = [(b - a).total_seconds() / 3600 for a, b in zip(buys, buys[1:])]
    assert gaps and min(gaps) >= 12


def test_coin_scope_refuge_sells_falling_coin_and_keeps_others_eligible():
    cfg = make_cfg(mode="momentum", safe_mode=True, safe_scope="coin", market_ema_hours=10,
                   safe_exit_below=0.05, safe_reenter_above=0.0)
    s = JumpStrategy(cfg)
    for _ in range(12):
        s.on_bar(np.array([100.0, 100.0, 100.0]))
    s.on_bar(np.array([70.0, 101.0, 100.0]))  # BTC s'effondre seule
    assert s.decide(0, 0).target is CASH  # on lâche BTC même pendant le délai minimum
    assert s.decide(CASH, np.inf).target == 1  # ETH, au vert et la plus forte


def test_single_coin_trend_follower():
    cfg = Config(coins=["BTC"], timeframe="1h", costs={"fee_rate": 0, "slippage": 0},
                 strategy={"mode": "momentum", "safe_scope": "coin", "market_ema_hours": 10,
                           "ratio_ema_hours": 2, "safe_exit_below": 0.05, "safe_reenter_above": 0.0})
    idx = pd.date_range("2024-01-01", periods=40, freq="1h", tz="UTC")
    prices = [100] * 12 + [110] * 8 + [60] * 20  # hausse puis krach
    df = pd.DataFrame({"BTC": prices}, index=idx, dtype=float)
    r = run_backtest(cfg, df, df)
    assert [t.side for t in r.trades][-1] == "sell"  # sorti en EUR pendant le krach


def test_direct_pair_jump_costs_one_order():
    rows = [[100, 100, 100]] * 5 + [[100, 50, 100]] + [[100, 50, 100]] * 3
    base = {"fee_rate": 0.01, "slippage": 0.0, "direct_slippage": 0.0}
    results = {}
    for direct in ([], ["BTC"]):
        cfg = make_cfg()
        cfg.costs = cfg.costs.model_copy(update={**base, "direct_pairs": direct})
        # On démarre en BTC : premier achat = BTC (toutes égales -> indice 0)
        r = run_backtest(cfg, frame(rows), frame(rows))
        results[bool(direct)] = r
    assert any(t.side == "swap" for t in results[True].trades)
    assert not any(t.side == "swap" for t in results[False].trades)
    assert results[True].equity.iloc[-1] > results[False].equity.iloc[-1]


def test_daily_decisions_only_at_midnight_close():
    cfg = make_cfg(decision_every_hours=24)
    rows = [[100, 100, 100]] * 60 + [[100, 50, 100]] * 30
    r = run_backtest(cfg, frame(rows), frame(rows))
    # Les ordres sont exécutés à l'ouverture qui suit une clôture de minuit -> à 00:00.
    assert r.trades and all(t.time.hour == 0 for t in r.trades)


# --- Stratégie ensemble ----------------------------------------------------
from bot.backtest import run_backtest_weights


def ens_cfg(**ens):
    base = {"horizons_days": [0.1, 0.2], "decision_every_hours": 1, "rebalance_threshold": 0.1}
    base.update(ens)
    return Config(coins=COINS, timeframe="1h", strategy_type="ensemble", ensemble=base,
                  costs={"fee_rate": 0.0, "slippage": 0.0})


def test_ensemble_goes_partially_in_and_out():
    up = [[100 + i, 100 + i, 100 + i] for i in range(20)]
    down = [[120 - 3 * i, 120 - 3 * i, 120 - 3 * i] for i in range(20)]
    df = frame(up + down)
    r = run_backtest_weights(ens_cfg(), df, df)
    assert any(t.side == "buy" for t in r.trades) and r.trades[-1].side == "sell"


def test_ensemble_flat_market_no_fees_keeps_capital():
    rows = [[100, 50, 10]] * 50
    r = run_backtest_weights(ens_cfg(), frame(rows), frame(rows))
    assert r.equity.iloc[-1] == pytest.approx(200)


def test_ensemble_fees_reduce_equity():
    up = [[100 * 1.01 ** i] * 3 for i in range(40)]
    df = frame(up)
    free = run_backtest_weights(ens_cfg(), df, df)
    cfg = ens_cfg()
    cfg.costs.fee_rate = 0.01
    paid = run_backtest_weights(cfg, df, df)
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]
