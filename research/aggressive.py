"""More aggressive variants of the ensemble strategy (2026-12-07).

Goal: more return, accepting deeper drawdowns. Same simulator as
research/crypto_crypto.py (daily CoinMetrics prices, cash USDC, real Kraken
routes, 0.40% maker fee; one run at the 0.80% taker fee as a check), before
tax. Two baskets (SOL has no CoinMetrics history): BTC/ETH/XRP/TRX from
2019-01-15 and BTC/ETH/XRP from 2018-01-01, each split in two periods. Every
variant runs on 12 neighbouring settings (buffer +/-1%, threshold factor
0.6-0.9) and is judged on the median, to avoid picking a lucky setting.

  current            exposure 1 (the bot before 2026-12-07)
  vol 0.8 / no vol   looser / no volatility target
  buffer 0           a coin votes "up" as soon as it is above its average
  binary             full slot as soon as half the trend lengths vote up
  slow exit          the score only drops once it falls to 25% or less
  x1.5 / x2          every position x1.5 / x2, total capped at 100%
  fully invested     all the money in the coins trending up
  top 1 / top 2      only the 1 / 2 strongest coins, 1/k of the portfolio each

Result: only x2 wins on both baskets, in median and with the taker fee
(4 coins): +1338% vs +866% (4 coins), +520% vs +416% (3 coins), but max
drawdown -56/-61% vs -36/-39%. Top 2 trades ~180 times a year and collapses
at the taker fee; dropping the volatility target, fully invested, top 1 and
binary are worse everywhere. Adopted as ensemble.exposure: 2.0.

    python -m research.aggressive <coinmetrics csv dir> <exchange-rates daily.csv> [out.csv]
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from bot.config import load_config
from bot.ensemble import EnsembleStrategy
from research.crypto_crypto import load, simulate

def _score_scale(s):
    e = s.cfg.ensemble
    score = (s.prev_logp[None, :] - s.ema > e.buffer).mean(axis=0)
    scale = np.ones(len(score))
    if e.target_vol:
        scale = np.clip(e.target_vol / np.maximum(np.sqrt(s.var * 24 * 365), 1e-9), 0, 1)
    return score, scale

def boost(k):
    class B(EnsembleStrategy):
        def target_weights(self):
            w, r = super().target_weights(); w = w * k
            return (w / w.sum() if w.sum() > 1 else w), r
    return B

class Full(EnsembleStrategy):
    def target_weights(self):
        w, r = super().target_weights()
        return (w / w.sum() if w.sum() > 0 else w), r

def topk(k):
    """Only the k strongest coins (score, then distance above the 50-day avg), 1/k each x score x vol scale."""
    class T(EnsembleStrategy):
        def target_weights(self):
            score, scale = _score_scale(self)
            dist = self.prev_logp - self.ema[1]
            order = np.lexsort((-dist, -score))[:k]
            w = np.zeros(len(score))
            w[order] = score[order] * scale[order] / k
            return w, ""
    return T

class Binary(EnsembleStrategy):
    """Full slot as soon as half the horizons vote yes."""
    def target_weights(self):
        score, scale = _score_scale(self)
        return (score >= 0.5) * scale / len(score), ""

class Sticky(EnsembleStrategy):
    """Slower exit: the score only goes down once it drops to 25% or less (keeps the max since entry)."""
    held = None
    def target_weights(self):
        score, scale = _score_scale(self)
        if self.held is None: self.held = np.zeros(len(score))
        self.held = np.where(score <= 0.25, score, np.maximum(self.held, score))
        return self.held * scale / len(score), ""

VARIANTS = {  # name: (class, overrides)
    "current": (EnsembleStrategy, {}),
    "vol 0.8": (EnsembleStrategy, {"target_vol": 0.8}),
    "no vol target": (EnsembleStrategy, {"target_vol": 0}),
    "buffer 0": (EnsembleStrategy, {"buffer": 0.0}),
    "binary (>=50% votes)": (Binary, {}),
    "slow exit": (Sticky, {}),
    "x1.5": (boost(1.5), {}),
    "x2": (boost(2.0), {}),
    "fully invested": (Full, {}),
    "top 2": (topk(2), {}),
    "top 1": (topk(1), {}),
    "no vol + x2": (boost(2.0), {"target_vol": 0}),
    "no vol + top 2": (topk(2), {"target_vol": 0}),
    "no vol + fully inv.": (Full, {"target_vol": 0}),
    "no vol + slow exit": (Sticky, {"target_vol": 0}),
}
_G = {}
def _init(g): _G.update(g)

def _run(job):
    data, variant, buf_d, thr, fee = job
    coins, px, start, split = _G[data]
    cfg = _G["cfg"].model_copy(deep=True)
    cls, ov = VARIANTS[variant]
    for k, v in ov.items(): setattr(cfg.ensemble, k, v)
    cfg.ensemble.buffer = max(0.0, cfg.ensemble.buffer + buf_d)
    cfg.costs.fee_rate = fee
    r = simulate(cfg, px, coins, "USDC", ["BTC", "USDC"], True, start, tax_rate=0.0, with_equity=True,
                 thr_factor=thr, strategy_cls=cls)
    eq = r["equity"]; part = lambda x: x.iloc[-1] / x.iloc[0] - 1
    dd = lambda x: (x / x.cummax() - 1).min()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    tot = part(eq)
    yearly = eq.resample("YE").last().pct_change()
    return dict(data=data, variant=variant, buf_d=buf_d, thr=thr, fee=fee, total=tot, annual=(1 + tot) ** (1 / yrs) - 1,
                max_dd=r["max_dd"], p1=part(eq.loc[:split]), p2=part(eq.loc[split:]), dd1=dd(eq.loc[:split]),
                dd2=dd(eq.loc[split:]), orders_yr=r["orders_yr"], cash_time=r["cash_time"], fees=r["fees"],
                worst_year=yearly.min())

def main():
    src = Path(sys.argv[1]); fx = Path(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else "research/aggressive.csv"
    cfg = load_config("config.yaml"); cfg.strategy_type = "ensemble"
    cfg.ensemble.exposure = 1.0  # variants below apply their own multiplier
    g = {"cfg": cfg}
    for coins, start, split in ((["BTC", "ETH", "XRP", "TRX"], "2019-01-15", "2022-07-01"),
                                (["BTC", "ETH", "XRP"], "2018-01-01", "2022-03-01")):
        px = load(src, fx, coins); px["USDC"] = 1.0
        g[f"{len(coins)} coins"] = (coins, px, start, split)
        b = px["BTC"].loc[start:]
        print(f"hold BTC {len(coins)}c: {b.iloc[-1]/b.iloc[0]-1:+.0%} dd {(b/b.cummax()-1).min():+.0%} "
              f"p1 {b.loc[:split].iloc[-1]/b.iloc[0]-1:+.0%} p2 {b.loc[split:].iloc[-1]/b.loc[split:].iloc[0]-1:+.0%}", flush=True)
    jobs = [(d, v, bd, th, 0.004) for d in ("4 coins", "3 coins") for v in VARIANTS
            for bd, th in itertools.product((-0.01, 0.0, 0.01), (0.6, 0.7, 0.8, 0.9))]
    jobs += [(d, v, 0.0, 0.8, 0.008) for d in ("4 coins", "3 coins") for v in VARIANTS]
    with ProcessPoolExecutor(os.cpu_count(), initializer=_init, initargs=(g,)) as ex:
        rows = list(ex.map(_run, jobs, chunksize=4))
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    m = d[d.fee == 0.004]
    base = m[(m.buf_d == 0) & (m.thr == 0.8)].set_index(["data", "variant"])
    nb = m.groupby(["data", "variant"]).agg(med_total=("total", "median"), min_total=("total", "min"),
                                             med_dd=("max_dd", "median"), worst_dd=("max_dd", "min"))
    taker = d[d.fee == 0.008].set_index(["data", "variant"])["total"].rename("taker")
    t = base[["total", "annual", "max_dd", "p1", "p2", "worst_year", "orders_yr"]].join(nb).join(taker)
    f = {c: "{:+.0%}".format for c in t.columns} | {"orders_yr": "{:.0f}".format}
    pd.set_option("display.width", 250)
    for k, g in t.groupby(level=0):
        print(f"\n=== {k} ===")
        print(g.droplevel(0).sort_values("med_total", ascending=False).to_string(formatters=f))

if __name__ == "__main__":
    main()
