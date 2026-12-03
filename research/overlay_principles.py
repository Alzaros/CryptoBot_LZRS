"""Principes tirés des articles et études envoyés / trouvés (2026-12-03),
ajoutés PAR-DESSUS la stratégie actuelle du bot :

  a. Croix d'or (IG) : ne garder une crypto que si sa moyenne 50 j > moyenne 200 j.
  b. RSI (IG, Cryptoast) : réduire de moitié une crypto en surachat (RSI 14 j > 70).
  c. Momentum temporel (Liu & Tsyvinski, NBER w24877) : 5e vote "le prix a monté sur 4 semaines".
  d. Momentum entre cryptos (Liu, Tsyvinski & Wu) : surpondérer (x1,5) la moitié du
     panier qui a le plus monté sur 4 semaines, sous-pondérer (x0,5) l'autre.
  (Gestion de la volatilité, Moreira & Muir : déjà dans le bot, target_vol 0,5.)

Mêmes données et frais que research/strategy_ideas.py.

    python -m research.overlay_principles <dossier des csv coinmetrics>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bot.ensemble as ens
from bot.backtest import curve_stats, run_backtest_weights
from bot.config import load_config
from bot.data import load_prices
from research.basket_candidates import load as load_daily

BASE = ens.EnsembleStrategy


def make_strategy(overlays):
    class Overlay(BASE):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.daily: list[np.ndarray] = []
            self._last_day = None

        def on_bar(self, closes, bar_open_time=None, bar_hours=None):
            super().on_bar(closes, bar_open_time, bar_hours)
            day = None if bar_open_time is None else (bar_open_time + pd.Timedelta(hours=bar_hours or self.cfg.bar_hours)).floor("D")
            if day != self._last_day or day is None:
                self.daily.append(np.asarray(closes, dtype=float))
                self._last_day = day
            else:
                self.daily[-1] = np.asarray(closes, dtype=float)
            if len(self.daily) > 260:
                self.daily.pop(0)

        def target_weights(self):
            w, note = super().target_weights()
            d = np.array(self.daily)
            n = len(self.cfg.coins)
            if len(d) < 201:
                return w, note
            px = d[-1]
            if "c" in overlays:  # 5th vote: 28-day momentum
                e = self.cfg.ensemble
                votes = (self.prev_logp[None, :] - self.ema > e.buffer).sum(axis=0)
                mom = px / d[-29] - 1 > 0
                score5 = (votes + mom) / (len(e.horizons_days) + 1)
                score4 = votes / len(e.horizons_days)
                with np.errstate(invalid="ignore", divide="ignore"):
                    w = np.where(score4 > 0, w / np.maximum(score4, 1e-9) * score5, score5 * (w.max() * 0 + 1) / n *
                                 (np.clip(self.cfg.ensemble.target_vol / np.maximum(np.sqrt(self.var * 24 * 365), 1e-9), 0, 1)
                                  if self.cfg.ensemble.target_vol else 1))
            if "a" in overlays:  # golden cross filter
                w = np.where(d[-50:].mean(axis=0) > d[-200:].mean(axis=0), w, 0.0)
            if "b" in overlays:  # RSI > 70 -> half
                diff = np.diff(d[-60:], axis=0)
                up = pd.DataFrame(np.clip(diff, 0, None)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1].to_numpy()
                dn = pd.DataFrame(np.clip(-diff, 0, None)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1].to_numpy()
                rsi = 100 - 100 / (1 + up / np.maximum(dn, 1e-12))
                w = np.where(rsi > 70, w * 0.5, w)
            if "d" in overlays and n > 1:  # cross-sectional momentum tilt
                ret = px / d[-29] - 1
                rank = ret.argsort().argsort()
                w = w * np.where(rank >= n / 2, 1.5, 0.5)
            return w, note
    return Overlay


VARIANTS = {"bot actuel": "", "a. + croix d'or 50/200": "a", "b. + RSI surachat": "b",
            "c. + vote momentum 4 sem.": "c", "d. + momentum entre cryptos": "d",
            "a + c": "ac", "c + d": "cd"}


def run(cfg, o, c, start, split, overlays):
    ens.EnsembleStrategy = make_strategy(overlays)
    try:
        r = run_backtest_weights(cfg, o, c)
    finally:
        ens.EnsembleStrategy = BASE
    eq = r.equity.loc[start:]
    st = curve_stats(eq)
    p1, p2 = eq.loc[:split], eq.loc[split:]
    return dict(ret=st["return"], max_dd=st["max_drawdown"], calmar=st["calmar"],
                p1=p1.iloc[-1] / p1.iloc[0] - 1, p2=p2.iloc[-1] / p2.iloc[0] - 1,
                orders_yr=len(r.trades) / ((eq.index[-1] - eq.index[0]).days / 365.25))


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
    rows = []
    for name, ov in VARIANTS.items():
        rows.append(dict(data="BTC 2016-2026", variant=name,
                         **run(a, oa.loc["2015-01-01":], ca.loc["2015-01-01":], "2016-01-01", "2021-01-01", ov)))
        rows.append(dict(data="panier 2018-2026", variant=name,
                         **run(b, ob.loc["2017-06-01":], cb.loc["2017-06-01":], "2018-01-01", "2022-01-01", ov)))
    df = pd.DataFrame(rows)
    df.to_csv("research/overlay_principles.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.sort_values(["data"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
