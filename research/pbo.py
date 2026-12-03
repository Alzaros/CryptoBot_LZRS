"""Probabilité de surapprentissage du backtest (PBO, méthode CSCV de Bailey,
Borwein, López de Prado & Zhu) sur la grille de 108 réglages de la stratégie
ensemble, BTC 2016 -> 2026 (même grille que research/tune_walk_forward.py).

On coupe l'historique en 16 blocs ; pour chacune des 12 870 façons d'en
choisir 8 pour "apprendre", on prend le meilleur réglage (ratio de Sharpe)
sur ces 8 blocs et on regarde son rang sur les 8 autres. PBO = part des cas
où le "meilleur" tombe dans la moitié basse hors échantillon.

    python -m research.pbo
"""
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import research.tune_walk_forward  # noqa: F401  (sets the 108-setting grid)
import scripts.walk_forward as wf
from bot.config import load_config
from bot.data import load_prices

CURRENT = "long/vol=0.5/thr=0.2/24h/buf=0.02"


def main():
    cfg = load_config("config.yaml")
    cfg.strategy_type, cfg.coins = "ensemble", ["BTC"]
    cfg.risk.emergency_drop = None
    o, c = load_prices(["BTC"], "30m", "bitstamp", "data")
    combos = list(itertools.product(wf.HORIZONS, wf.TARGET_VOL, wf.THRESHOLD, wf.EVERY_H, wf.BUFFER))
    with ProcessPoolExecutor(os.cpu_count(), initializer=wf._init, initargs=(cfg, o, c)) as ex:
        curves = dict(ex.map(wf._run, combos))
    eq = pd.DataFrame(curves).loc["2016-01-01":]
    rets = eq.pct_change().dropna()
    blocks = np.array_split(np.arange(len(rets)), 16)
    sharpe = lambda r: r.mean() / r.std() if r.std() > 0 else 0.0
    logits, cur_ranks = [], []
    for train in itertools.combinations(range(16), 8):
        test = [b for b in range(16) if b not in train]
        tr = rets.iloc[np.concatenate([blocks[b] for b in train])]
        te = rets.iloc[np.concatenate([blocks[b] for b in test])]
        s_tr = tr.apply(sharpe)
        s_te = te.apply(sharpe)
        best = s_tr.idxmax()
        rank = (s_te.rank(pct=True))[best]
        logits.append(np.log(rank / (1 - rank + 1e-12)))
        cur_ranks.append(s_te.rank(pct=True)[CURRENT])
    logits = np.array(logits)
    print(f"{eq.shape[1]} réglages, {len(logits)} découpages")
    print(f"PBO (le meilleur en apprentissage finit dans la moitié basse) : {(logits <= 0).mean():.0%}")
    print(f"Réglage actuel : rang médian hors échantillon {np.median(cur_ranks):.0%} "
          f"(100 % = le meilleur), dans la moitié haute {np.mean(np.array(cur_ranks) > 0.5):.0%} du temps")
    full = rets.apply(sharpe).rank(pct=True)
    print(f"Réglage actuel sur tout l'historique : rang {full[CURRENT]:.0%}")


if __name__ == "__main__":
    main()
