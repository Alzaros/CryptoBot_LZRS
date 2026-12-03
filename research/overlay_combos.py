"""Toutes les combinaisons des 4 principes de research/overlay_principles.py
(a croix d'or, b RSI, c vote momentum 4 sem., d momentum entre cryptos),
sur BTC (30 min, 2016 -> 2026) et le panier BTC/ETH/XRP/TRX (jour, 2018 -> 2026).
Résultats depuis 2020 et depuis 2022, puis probabilité de surapprentissage (CSCV)
sur les 16 variantes.

    python -m research.overlay_combos <dossier des csv coinmetrics>
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import bot.ensemble as ens
import research.overlay_principles as op
from bot.backtest import curve_stats, run_backtest_weights
from bot.config import load_config
from bot.data import load_prices
from research.basket_candidates import load as load_daily

COMBOS = [""] + ["".join(x) for k in (1, 2, 3, 4) for x in itertools.combinations("abcd", k)]
_G = {}


def _init(data):
    _G.update(data)


def _run(job):
    ds, ov = job
    cfg, o, c = _G[ds]
    ens.EnsembleStrategy = op.make_strategy(ov)
    r = run_backtest_weights(cfg, o, c)
    return ds, ov, r.equity.resample("1D").last().dropna()


def pbo(eq: pd.DataFrame, n_blocks=16):
    rets = eq.pct_change().dropna()
    blocks = np.array_split(np.arange(len(rets)), n_blocks)
    sh = lambda r: r.mean() / r.std() if r.std() > 0 else 0.0
    below, base_rank = [], []
    for train in itertools.combinations(range(n_blocks), n_blocks // 2):
        test = [b for b in range(n_blocks) if b not in train]
        s_tr = rets.iloc[np.concatenate([blocks[b] for b in train])].apply(sh)
        s_te = rets.iloc[np.concatenate([blocks[b] for b in test])].apply(sh).rank(pct=True)
        below.append(s_te[s_tr.idxmax()] <= 0.5)
        base_rank.append(s_te["actuel"])
    return np.mean(below), np.median(base_rank)


def main():
    base = load_config("config.yaml")
    base.strategy_type = "ensemble"
    base.risk.max_drawdown, base.risk.emergency_drop = 0.999, None
    a = base.model_copy(deep=True)
    a.coins, a.ensemble.rebalance_threshold = ["BTC"], 0.2
    oa, ca = load_prices(["BTC"], "30m", "bitstamp", "data")
    b = base.model_copy(deep=True)
    coins = ["BTC", "ETH", "XRP", "TRX"]
    b.coins, b.timeframe, b.ensemble.rebalance_threshold = coins, "1d", 0.2
    ob, cb = load_daily(Path(sys.argv[1]), coins)
    data = {"BTC": (a, oa.loc["2015-01-01":], ca.loc["2015-01-01":]),
            "panier": (b, ob.loc["2017-06-01":], cb.loc["2017-06-01":])}
    jobs = [(ds, ov) for ds in data for ov in COMBOS]
    with ProcessPoolExecutor(os.cpu_count(), initializer=_init, initargs=(data,)) as ex:
        res = list(ex.map(_run, jobs))
    curves = {ds: {} for ds in data}
    for ds, ov, eq in res:
        curves[ds][ov or "actuel"] = eq
    pd.set_option("display.width", 200)
    for ds in data:
        eqs = pd.DataFrame(curves[ds]).dropna()
        rows = []
        for name in eqs.columns:
            row = {"variante": "+".join(name) if name != "actuel" else "actuel"}
            for start in ("2020-01-01", "2022-01-01"):
                s = curve_stats(eqs[name].loc[start:])
                y = start[:4]
                row.update({f"an_{y}": s["cagr"], f"dd_{y}": s["max_drawdown"], f"calmar_{y}": s["calmar"]})
            rows.append(row)
        df = pd.DataFrame(rows).sort_values("calmar_2020", ascending=False)
        print(f"\n=== {ds} ===")
        print(df.round(2).to_string(index=False))
        p, rk = pbo(eqs.loc["2018-01-01":])
        print(f"PBO sur les 16 variantes : {p:.0%} ; rang médian hors échantillon du bot actuel : {rk:.0%}")


if __name__ == "__main__":
    main()
