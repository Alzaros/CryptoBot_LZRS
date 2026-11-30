"""Trois idées testées contre la stratégie actuelle (2026-11-30) :

  2. Rentrer plus tôt : ajouter des moyennes courtes aux votes.
  3. Sortir plus vite : stop suiveur, vendre une crypto qui perd X % depuis son
     plus haut des N dernières heures (vérifié à chaque bougie), puis la
     bloquer un temps. C'est l'"emergency exit" existant avec d'autres réglages.
  4. Mise selon l'agitation du marché : volatilité cible (target_vol).

Deux jeux de données :
  A. BTC seul, bougies 30 min, 2015 -> 2026 (Bitstamp, data/bitstamp/BTC_30m.csv)
  B. Panier BTC/ETH/XRP/TRX, bougies journalières, 2018 -> 05/2026 (CoinMetrics)
Frais maker 0,40 % + 0,10 %. Chaque idée est testée seule, à partir des
réglages actuels, puis jugée sur DEUX périodes séparées.

    python -m research.strategy_ideas <dossier des csv coinmetrics>
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from bot.backtest import curve_stats, run_backtest_weights
from bot.config import load_config
from bot.data import load_prices
from research.basket_candidates import load as load_daily

VARIANTS = {"actuel": {}}
for name, h in {"+10 j": [10, 20, 50, 100, 200], "+5 j": [5, 20, 50, 100, 200],
                "+5 +10 j": [5, 10, 20, 50, 100, 200], "10/20/50/100": [10, 20, 50, 100]}.items():
    VARIANTS[f"2. moyennes {name}"] = {"horizons_days": h}
for drop in [0.08, 0.10, 0.15, 0.20]:
    for win in [72, 168]:
        for cool in [24, 168]:
            VARIANTS[f"3. stop -{drop:.0%} sur {win} h, bloqué {cool} h"] = {
                "emergency_drop": drop, "emergency_window_hours": win, "emergency_cooldown_hours": cool}
for tv in [None, 0.3, 0.4, 0.6, 0.8]:
    VARIANTS[f"4. volatilité cible {tv or 'aucune'}"] = {"target_vol": tv}

DATASETS = {"A": dict(start="2016-01-01", split="2021-01-01"), "B": dict(start="2018-01-01", split="2022-01-01")}
_G = {}


def _init(data):
    _G.update(data)


def _run(job):
    ds, name = job
    cfg, o, c = _G[ds]
    cfg = cfg.model_copy(deep=True)
    cfg.risk.max_drawdown, cfg.risk.emergency_drop = 0.999, None
    for k, v in VARIANTS[name].items():
        if k.startswith("emergency"):
            setattr(cfg.risk, k, v)
        else:
            setattr(cfg.ensemble, k, v)
    r = run_backtest_weights(cfg, o, c)
    d = DATASETS[ds]
    eq = r.equity.loc[d["start"]:]
    st = curve_stats(eq)
    part = lambda x: dict(ret=x.iloc[-1] / x.iloc[0] - 1, dd=(x / x.cummax() - 1).min())
    p1, p2 = part(eq.loc[:d["split"]]), part(eq.loc[d["split"]:])
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    n = sum(t.time >= eq.index[0] for t in r.trades)
    return dict(data=ds, variant=name, ret=st["return"], max_dd=st["max_drawdown"], calmar=st["calmar"],
                sharpe=st["sharpe"], p1_ret=p1["ret"], p1_dd=p1["dd"], p2_ret=p2["ret"], p2_dd=p2["dd"],
                orders_yr=n / yrs, stops=r.emergency_exits)


def main():
    base = load_config("config.yaml")
    base.strategy_type = "ensemble"
    a = base.model_copy(deep=True)
    a.coins, a.ensemble.rebalance_threshold = ["BTC"], 0.2
    oa, ca = load_prices(["BTC"], "30m", "bitstamp", "data")
    b = base.model_copy(deep=True)
    coins = ["BTC", "ETH", "XRP", "TRX"]
    b.coins, b.timeframe, b.ensemble.rebalance_threshold = coins, "1d", 0.2
    ob, cb = load_daily(Path(sys.argv[1]), coins)
    data = {"A": (a, oa.loc["2015-01-01":], ca.loc["2015-01-01":]), "B": (b, ob.loc["2017-06-01":], cb.loc["2017-06-01":])}
    jobs = [(ds, v) for ds in DATASETS for v in VARIANTS]
    with ProcessPoolExecutor(os.cpu_count(), initializer=_init, initargs=(data,)) as ex:
        rows = list(ex.map(_run, jobs))
    df = pd.DataFrame(rows)
    df.to_csv("research/strategy_ideas.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    for ds, d in DATASETS.items():
        print(f"\n=== {ds}: {d['start']} -> fin, période 1 jusqu'à {d['split']} ===")
        print(df[df.data == ds].drop(columns="data").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
