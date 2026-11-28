"""
Recherche de réglages ROBUSTES pour le suivi de tendance.

Pour chaque combinaison, on mesure le résultat sur deux périodes séparées
(2022-2024 et 2025-aujourd'hui) et on classe par la PIRE des deux, pas par
le total. Un bon réglage doit tenir sur les deux périodes, et ses voisins
(réglages proches) doivent aussi être bons : sinon c'est de la chance.

    python -m scripts.sweep_trend --coins BTC
    python -m scripts.sweep_trend --coins BTC,ETH
    python -m scripts.sweep_trend --coins BTC --split 2024-07-01 --top 30

Garde-fou désactivé pendant la recherche (on juge la stratégie seule).
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from bot.backtest import run_backtest
from bot.config import load_config
from bot.data import load_prices

TREND_EMA_H = [480, 720, 1200, 2400]  # tendance de fond : 20, 30, 50, 100 jours
EXIT = [0.02, 0.03, 0.05, 0.08]  # feu rouge : X % sous la tendance
REENTER = [0.0, -0.02]  # feu vert : au-dessus de la tendance, ou 2 % au-dessus
EVERY_H = [0.5, 4, 24]  # décision toutes les 30 min, 4 h ou 1 jour

_G = {}


def _init(cfg, opens, closes, split):
    _G.update(cfg=cfg, opens=opens, closes=closes, split=split)


def _run(combo):
    ema, ex, re, every = combo
    cfg = _G["cfg"].model_copy(deep=True)
    s = cfg.strategy
    s.mode, s.safe_mode, s.safe_scope = "momentum", True, "coin"
    s.market_ema_hours, s.safe_exit_below, s.safe_reenter_above = ema, ex, re
    s.decision_every_hours = every
    cfg.risk.max_drawdown = 0.999
    o, c, split = _G["opens"], _G["closes"], _G["split"]
    full = run_backtest(cfg, o, c)
    st = full.stats()
    # Résultats par période, découpés dans UN seul backtest continu
    # (pas de redémarrage à froid au début de la période 2).
    def period(curve, part):
        x = curve.loc[:split] if part == 1 else curve.loc[split:]
        return x.iloc[-1] / x.iloc[0] - 1
    btc = next(iter(full.benchmarks.values()))
    p1, p2 = period(full.equity, 1), period(full.equity, 2)
    return {
        "tendance_j": ema / 24, "sortie": ex, "retour": -re, "decision_h": every,
        "total": st["rendement"], "pire_baisse": st["pire_baisse"], "ordres": st["ordres"],
        "periode_1": p1, "periode_2": p2,
        "vs_btc_1": p1 - period(btc, 1), "vs_btc_2": p2 - period(btc, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--coins", default="BTC")
    p.add_argument("--split", default="2025-01-01", help="date qui sépare les deux périodes")
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg.coins = [x.strip().upper() for x in args.coins.split(",")]
    opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
    combos = list(itertools.product(TREND_EMA_H, EXIT, REENTER, EVERY_H))
    print(f"{len(combos)} réglages à tester sur {', '.join(cfg.coins)}...")

    rows = []
    workers = max(1, (os.cpu_count() or 1))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(cfg, opens, closes, args.split)) as ex:
        for i, row in enumerate(ex.map(_run, combos), 1):
            rows.append(row)
            print(f"\r{i}/{len(combos)}", end="", flush=True)
    print("\n")

    df = pd.DataFrame(rows)
    df["pire_vs_btc"] = df[["vs_btc_1", "vs_btc_2"]].min(axis=1)
    df = df.sort_values("pire_vs_btc", ascending=False)
    df.to_csv("sweep_trend_results.csv", index=False)

    out = df.head(args.top).copy()
    for col in ["total", "pire_baisse", "periode_1", "periode_2", "vs_btc_1", "vs_btc_2", "pire_vs_btc"]:
        out[col] = out[col].map(lambda x: f"{x:+.0%}")
    for col in ["sortie", "retour"]:
        out[col] = out[col].map(lambda x: f"{x:.0%}")
    print(f"Période 1 : début -> {args.split}   |   Période 2 : {args.split} -> fin")
    print("Classement par 'pire_vs_btc' = écart avec garder du BTC sur la PLUS MAUVAISE des deux périodes\n")
    print(out.to_string(index=False))
    n_good = int((df["pire_vs_btc"] > 0).sum())
    print(f"\n{n_good}/{len(df)} réglages battent garder du BTC sur les DEUX périodes.")
    print("Tableau complet enregistré dans sweep_trend_results.csv")


if __name__ == "__main__":
    main()
