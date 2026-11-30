"""Backtest de variantes plus réactives de la stratégie ensemble, BTC seul.

Données : Bitstamp BTC/USD 1 min (github.com/ff137/bitstamp-btcusd-minute-data),
regroupées en bougies de 30 min dans data/bitstamp/BTC_30m.csv.
Frais : 0,40 % + 0,10 % de glissement par ordre (config.yaml).
"""
import itertools, os, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from bot.backtest import run_backtest_weights, curve_stats
from bot.config import load_config
from bot.data import load_prices

START, SPLIT = "2021-06-01", "2025-01-01"   # 2021-06 -> warm-up of the 200-day averages before 2022
HORIZONS = {
    "actuel 20/50/100/200 j": [20, 50, 100, 200],
    "court 5/10/20/50 j": [5, 10, 20, 50],
    "tres court 1/3/7/14 j": [1, 3, 7, 14],
    "ultra 6h/12h/1j/2j": [0.25, 0.5, 1, 2],
    "un seul 3 j": [3],
    "un seul 1 j": [1],
}
EVERY = {"1x/jour": 24, "toutes les 4h": 4, "toutes les heures": 1, "en continu (30 min)": 0.5}
THR = [0.1, 0.2]
BUF = [0.0, 0.02]
VOL = [None, 0.5]
# (frais, glissement) : sans frais, Kraken Pro maker 0,40 %, Kraken Pro taker 0,80 %
COSTS = [(0.0, 0.0), (0.004, 0.0005), (0.008, 0.001)]
_G = {}

def _init(cfg, o, c): _G.update(cfg=cfg, o=o, c=c)

def window(curve, a, b=None):
    x = curve.loc[a:b] if b else curve.loc[a:]
    return x.iloc[-1] / x.iloc[0] - 1

def _run(combo):
    h, e, thr, buf, vol, fee, slip = combo
    cfg = _G["cfg"].model_copy(deep=True)
    en = cfg.ensemble
    en.horizons_days, en.decision_every_hours, en.rebalance_threshold, en.buffer, en.target_vol = HORIZONS[h], EVERY[e], thr, buf, vol
    cfg.costs.fee_rate, cfg.costs.slippage = fee, slip
    cfg.risk.max_drawdown = 0.999
    cfg.risk.emergency_drop = None
    r = run_backtest_weights(cfg, _G["o"], _G["c"])
    eq = r.equity.loc["2022-01-01":]
    btc = r.benchmarks["Hold BTC"].loc["2022-01-01":]
    st = curve_stats(eq)
    n_orders = sum(t.time >= pd.Timestamp("2022-01-01", tz="UTC") for t in r.trades)
    fees = sum(t.value_eur for t in r.trades if t.time >= pd.Timestamp("2022-01-01", tz="UTC")) * (fee + slip)
    return dict(fee=fee, horizons=h, decision=e, threshold=thr, buffer=buf, target_vol=vol or 0,
                ret=st["return"], max_dd=st["max_drawdown"], sharpe=st["sharpe"], orders=n_orders,
                orders_per_year=n_orders / ((eq.index[-1] - eq.index[0]).days / 365.25),
                fees_paid=fees,
                p1=window(eq, None, SPLIT), p2=window(eq, SPLIT),
                vs_btc_1=window(eq, None, SPLIT) - window(btc, None, SPLIT),
                vs_btc_2=window(eq, SPLIT) - window(btc, SPLIT),
                last_3m=window(eq, "2026-09-01"), btc_last_3m=window(btc, "2026-09-01"))

def main():
    cfg = load_config("config.yaml")
    cfg.strategy_type, cfg.coins = "ensemble", ["BTC"]
    o, c = load_prices(["BTC"], "30m", "bitstamp", "data")
    o, c = o.loc[START:], c.loc[START:]
    combos = [(*k, f, sl) for f, sl in COSTS for k in itertools.product(HORIZONS, EVERY, THR, BUF, VOL)]
    with ProcessPoolExecutor(os.cpu_count(), initializer=_init, initargs=(cfg, o, c)) as ex:
        rows = list(ex.map(_run, combos))
    df = pd.DataFrame(rows)
    df.to_csv("research/reactive_results.csv", index=False)
    # Hold BTC reference
    eq = c["BTC"].loc["2022-01-01":]
    st = curve_stats(eq)
    print("HOLD BTC", f"{st['return']:+.0%}", f"DD {st['max_drawdown']:+.0%}", f"sharpe {st['sharpe']:.2f}",
          f"p1 {window(eq,None,SPLIT):+.0%} p2 {window(eq,SPLIT):+.0%} last3m {window(eq,'2026-09-01'):+.0%}")

if __name__ == "__main__":
    main()
