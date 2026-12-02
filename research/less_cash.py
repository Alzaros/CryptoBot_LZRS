"""Less time in cash: put the money the strategy leaves in cash into the
coins that are going up, instead of waiting in USDC/EUR.

The current ensemble gives each coin at most 1/n of the portfolio, scaled by
its trend score and volatility; the rest stays in cash. Variants:

  current     as in the bot.
  full        fully invested in the coins whose trend is up, in proportion to
              their score (cash only when no coin is trending up).
  boost x1.5  every position x1.5 (cash used for it), total <= 100%.
  boost x2    every position x2, total <= 100%.
  strongest   the cash share goes to the strongest coin (highest score x
              volatility scale), only if its trend is fully up (score 100%).
  strong only cash is shared between the coins whose trend is fully up.
  btc x1.5    every position x1.5, only while BTC's trend is fully up (the
              emergency exit to USDC stays when the market turns down).

Cash in USDC, real routes and measured pair costs, 0.40% maker fee, 30% flat
tax at withdrawal, French inflation. Judged on two separate periods (before
tax) and over the whole period (after tax, real), on two baskets.

    python -m research.less_cash <coinmetrics csv dir> <exchange-rates daily.csv> <cpi.csv>
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from bot.config import load_config
from bot.ensemble import EnsembleStrategy
from research.crypto_crypto import load, price_level, simulate


def _scores(s: EnsembleStrategy):
    e = s.cfg.ensemble
    score = (s.prev_logp[None, :] - s.ema > e.buffer).mean(axis=0)
    scale = np.ones(len(score))
    if e.target_vol:
        scale = np.clip(e.target_vol / np.maximum(np.sqrt(s.var * 24 * 365), 1e-9), 0, 1)
    return score, scale


class Full(EnsembleStrategy):
    def target_weights(self):
        w, reason = super().target_weights()
        if w.sum() > 0:
            w = w / w.sum()
        return w, reason


def boost(k):
    class Boost(EnsembleStrategy):
        def target_weights(self):
            w, reason = super().target_weights()
            w = w * k
            return (w / w.sum() if w.sum() > 1 else w), reason

    return Boost


class BtcBoost(EnsembleStrategy):
    def target_weights(self):
        w, reason = super().target_weights()
        score, _ = _scores(self)
        if score[self.cfg.coins.index("BTC")] == 1:
            w = w * 1.5
            w = w / w.sum() if w.sum() > 1 else w
        return w, reason


class Strongest(EnsembleStrategy):
    def target_weights(self):
        w, reason = super().target_weights()
        score, scale = _scores(self)
        best = int(np.argmax(score * scale))
        if score[best] == 1:
            w[best] += 1 - w.sum()
        return w, reason


class StrongOnly(EnsembleStrategy):
    def target_weights(self):
        w, reason = super().target_weights()
        score, _ = _scores(self)
        strong = score == 1
        if strong.any():
            w[strong] += (1 - w.sum()) * (w[strong] / w[strong].sum())
        return w, reason


VARIANTS = {"current": EnsembleStrategy, "full": Full, "boost x1.5": boost(1.5), "boost x2": boost(2.0),
            "strongest": Strongest, "strong only": StrongOnly, "btc x1.5": BtcBoost}
_G = {}


def _init(g):
    _G.update(g)


def _run(job):
    name, variant = job
    coins, px, start, split, level = _G[name]
    cfg = _G["cfg"]
    gross = simulate(cfg, px, coins, "USDC", ["BTC", "USDC"], True, start, tax_rate=0.0, with_equity=True,
                     strategy_cls=VARIANTS[variant])
    taxed = simulate(cfg, px, coins, "USDC", ["BTC", "USDC"], True, start, strategy_cls=VARIANTS[variant])
    eq = gross["equity"]
    part = lambda x: x.iloc[-1] / x.iloc[0] - 1
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    real = (1 + taxed["net"]) / level
    return dict(data=name, variant=variant, p1=part(eq.loc[:split]), p2=part(eq.loc[split:]),
                max_dd=gross["max_dd"], net=taxed["net"], real_net=real - 1, real_yr=real ** (1 / yrs) - 1,
                cash_time=gross["cash_time"], orders_yr=gross["orders_yr"])


def main():
    src, fx, cpi = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cfg = load_config("config.yaml")
    cfg.strategy_type = "ensemble"
    g = {"cfg": cfg}
    for coins, start, split in ((["BTC", "ETH", "XRP", "TRX"], "2019-01-15", "2022-07-01"),
                                (["BTC", "ETH", "XRP"], "2018-01-01", "2022-03-01")):
        px = load(src, fx, coins)
        px["USDC"] = 1.0  # EUR/USD neutralised
        level = price_level(cpi, pd.Timestamp(start, tz="UTC"), px.index[-1])
        g[f"{len(coins)} coins"] = (coins, px, start, split, level)
    jobs = [(n, v) for n in g if n != "cfg" for v in VARIANTS]
    with ProcessPoolExecutor(os.cpu_count(), initializer=_init, initargs=(g,)) as ex:
        rows = list(ex.map(_run, jobs))
    df = pd.DataFrame(rows)
    df.to_csv("research/less_cash.csv", index=False)
    pd.set_option("display.width", 200)
    pct = {k: "{:+.0%}".format for k in ["p1", "p2", "max_dd", "net", "real_net", "real_yr"]} | {
        "cash_time": "{:.0%}".format, "orders_yr": "{:.0f}".format}
    for name, d in df.groupby("data"):
        print(f"\n=== {name} ===")
        print(d.drop(columns="data").to_string(index=False, formatters=pct))


if __name__ == "__main__":
    main()
