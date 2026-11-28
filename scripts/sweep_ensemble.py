"""
Recherche de réglages ROBUSTES pour la stratégie "ensemble de tendances".

Même principe que sweep_trend : résultat mesuré sur deux périodes séparées,
classement par la PIRE des deux face à "garder du BTC".

    python -m scripts.sweep_ensemble --coins BTC
    python -m scripts.sweep_ensemble --coins BTC,ETH
    python -m scripts.sweep_ensemble --coins BTC,ETH,SOL,XRP
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from bot.backtest import run_backtest_weights
from bot.config import load_config
from bot.data import load_prices

HORIZONS = {"court": [5, 10, 20, 50], "moyen": [10, 20, 50, 100], "long": [20, 50, 100, 200]}
TARGET_VOL = [None, 0.5, 0.8]
THRESHOLD = [0.1, 0.2, 0.3]
EVERY_H = [4, 24]
BUFFER = [0.0, 0.02]

_G = {}


def _init(cfg, opens, closes, split):
    _G.update(cfg=cfg, opens=opens, closes=closes, split=split)


def _run(combo):
    hname, vol, thr, every, buf = combo
    cfg = _G["cfg"].model_copy(deep=True)
    e = cfg.ensemble
    e.horizons_days, e.target_vol, e.rebalance_threshold = HORIZONS[hname], vol, thr
    e.decision_every_hours, e.buffer = every, buf
    cfg.risk.max_drawdown = 0.999
    split = _G["split"]
    full = run_backtest_weights(cfg, _G["opens"], _G["closes"])
    st = full.stats()

    def period(curve, part):
        x = curve.loc[:split] if part == 1 else curve.loc[split:]
        return x.iloc[-1] / x.iloc[0] - 1

    btc = next(iter(full.benchmarks.values()))
    p1, p2 = period(full.equity, 1), period(full.equity, 2)
    return {
        "horizons": hname, "vol_cible": vol or 0, "seuil": thr, "decision_h": every, "marge": buf,
        "total": st["rendement"], "par_an": st["par_an"], "pire_baisse": st["pire_baisse"], "ordres": st["ordres"],
        "periode_1": p1, "periode_2": p2, "vs_btc_1": p1 - period(btc, 1), "vs_btc_2": p2 - period(btc, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--coins", default="BTC")
    p.add_argument("--split", default="2025-01-01")
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg.coins = [x.strip().upper() for x in args.coins.split(",")]
    opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
    combos = list(itertools.product(HORIZONS, TARGET_VOL, THRESHOLD, EVERY_H, BUFFER))
    print(f"{len(combos)} réglages à tester sur {', '.join(cfg.coins)}...")

    rows = []
    with ProcessPoolExecutor(os.cpu_count() or 1, initializer=_init, initargs=(cfg, opens, closes, args.split)) as ex:
        for i, row in enumerate(ex.map(_run, combos), 1):
            rows.append(row)
            print(f"\r{i}/{len(combos)}", end="", flush=True)
    print("\n")

    df = pd.DataFrame(rows)
    df["pire_vs_btc"] = df[["vs_btc_1", "vs_btc_2"]].min(axis=1)
    df = df.sort_values("pire_vs_btc", ascending=False)
    df.to_csv(f"sweep_ensemble_{'_'.join(cfg.coins)}.csv", index=False)

    out = df.head(args.top).copy()
    for col in ["total", "par_an", "pire_baisse", "periode_1", "periode_2", "vs_btc_1", "vs_btc_2", "pire_vs_btc"]:
        out[col] = out[col].map(lambda x: f"{x:+.0%}")
    print(f"Période 1 : début -> {args.split}   |   Période 2 : {args.split} -> fin\n")
    print(out.to_string(index=False))
    print(f"\n{int((df['pire_vs_btc'] > 0).sum())}/{len(df)} réglages battent garder du BTC sur les DEUX périodes.")
    print(f"Médiane des réglages : total {df['total'].median():+.0%}, pire baisse {df['pire_baisse'].median():+.0%}")


if __name__ == "__main__":
    main()
