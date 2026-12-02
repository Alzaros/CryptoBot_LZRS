"""Re-optimise the ensemble strategy now that orders are crypto/crypto
(cash in USDC, cost of each real Kraken route, tax only at withdrawal).

Cheaper and tax-free trades could make a more active bot worth it, so this
sweeps what controls how often it trades: rebalance threshold, decision
frequency, trend lengths, buffer, volatility target.

Overfitting guard: every setting is judged on TWO separate periods, before
tax (the tax depends on the whole path), and ranked by the WORSE of the two;
its after-tax result over the whole period is shown next to it. A setting is
only worth adopting if it beats the current one on both periods, on both
baskets, and its neighbours do well too.

Data:
  daily   CoinMetrics daily closes (BTC/ETH/XRP/TRX 2019-2026, BTC/ETH/XRP 2018-2026).
          Decision frequencies of 24 h and more only.
  30m     the bot's own 30-minute data (data/binance/*_30m.csv, see
          scripts/download_data.py; includes SOL). Allows 4 h / 12 h decisions.
          Much slower, so only the threshold and the decision frequency vary.
          Run it on the VPS, where Binance is reachable.

    python -m research.crypto_crypto_optimize daily <coinmetrics csv dir> <exchange-rates daily.csv>
    python -m research.crypto_crypto_optimize 30m <exchange-rates daily.csv> [--coins BTC,ETH,SOL,XRP,TRX]
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from bot.config import load_config
from bot.data import load_prices
from research.crypto_crypto import load, simulate

HORIZONS = {"current 20/50/100/200": [20, 50, 100, 200], "faster 10/20/50/100": [10, 20, 50, 100],
            "slower 50/100/200/300": [50, 100, 200, 300]}
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]  # x 1 / number of coins
BUFFERS = [0.0, 0.02]
TARGET_VOL = [None, 0.5]
CURRENT = dict(horizons="current 20/50/100/200", threshold=0.8, every=24, buffer=0.02, target_vol=0.5)
_G = {}


def load_30m(fx_file: Path, coins: list[str], data_dir: str = "data") -> pd.DataFrame:
    """The bot's 30-minute Binance closes (USDT ~ USD), converted to EUR."""
    _, c = load_prices(coins, "30m", "binance", data_dir)
    fx = pd.read_csv(fx_file)
    fx = fx[fx.Country == "Euro"]
    rate = pd.Series(fx["Exchange rate"].to_numpy(), index=pd.to_datetime(fx.Date, utc=True))
    rate = rate.reindex(c.index.union(rate.index)).ffill().reindex(c.index)
    eur = c.mul(rate, axis=0).dropna()
    eur["USDC"] = rate.loc[eur.index]
    eur["EUR"] = 1.0
    return eur


def _init(data):
    _G.update(data)


def _run(job):
    name, combo = job
    coins, prices, start, split, tf = _G[name]
    h, thr, every, buf, tv = combo
    cfg = _G["cfg"].model_copy(deep=True)
    e = cfg.ensemble
    e.horizons_days, e.decision_every_hours, e.buffer, e.target_vol = HORIZONS[h], every, buf, tv
    gross = simulate(cfg, prices, coins, "USDC", ["BTC", "USDC"], True, start, tax_rate=0.0, thr_factor=thr,
                     timeframe=tf, with_equity=True)
    taxed = simulate(cfg, prices, coins, "USDC", ["BTC", "USDC"], True, start, thr_factor=thr, timeframe=tf)
    eq = gross["equity"]
    part = lambda x: x.iloc[-1] / x.iloc[0] - 1
    return dict(data=name, horizons=h, threshold=thr, every=every, buffer=buf, target_vol=tv or 0,
                p1=part(eq.loc[:split]), p2=part(eq.loc[split:]), max_dd=gross["max_dd"],
                net=taxed["net"], net_yr=taxed["net_yr"], orders_yr=gross["orders_yr"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["daily", "30m"])
    p.add_argument("paths", nargs="+")
    p.add_argument("--coins", default="BTC,ETH,SOL,XRP,TRX")
    args = p.parse_args()
    cfg = load_config("config.yaml")
    cfg.strategy_type = "ensemble"
    data = {"cfg": cfg}
    if args.mode == "daily":
        src, fx = Path(args.paths[0]), Path(args.paths[1])
        for coins, start, split in ((["BTC", "ETH", "XRP", "TRX"], "2019-01-15", "2022-07-01"),
                                    (["BTC", "ETH", "XRP"], "2018-01-01", "2022-03-01")):
            px = load(src, fx, coins)
            px["USDC"] = 1.0  # EUR/USD neutralised: judge the settings, not the dollar
            data[f"{len(coins)} coins daily"] = (coins, px, start, split, "1d")
        everies = [24, 72, 168]
    else:
        coins = [c.strip().upper() for c in args.coins.split(",")]
        px = load_30m(Path(args.paths[0]), coins)
        start = (px.index[0] + pd.Timedelta(days=210)).strftime("%Y-%m-%d")  # after the 200-day warm-up
        mid = px.index[0] + (px.index[-1] - px.index[0]) * 0.6
        data[f"{len(coins)} coins 30m"] = (coins, px, start, mid.strftime("%Y-%m-%d"), "30m")
        everies = [4, 12, 24, 72]
    if args.mode == "daily":
        combos = list(itertools.product(HORIZONS, THRESHOLDS, everies, BUFFERS, TARGET_VOL))
    else:  # 30-minute bars are ~50x slower: only what decides how often the bot trades
        combos = list(itertools.product([CURRENT["horizons"]], [0.6, 0.8], everies, [0.02], [0.5]))
    jobs = [(name, c) for name in data if name != "cfg" for c in combos]
    with ProcessPoolExecutor(os.cpu_count(), initializer=_init, initargs=(data,)) as ex:
        rows = list(ex.map(_run, jobs, chunksize=4))
    df = pd.DataFrame(rows)
    df["worst"] = df[["p1", "p2"]].min(axis=1)
    df.to_csv(f"research/crypto_crypto_optimize_{args.mode}.csv", index=False)
    pd.set_option("display.width", 220)
    pct = {k: "{:+.0%}".format for k in ["p1", "p2", "worst", "max_dd", "net", "net_yr"]}
    for name, d in df.groupby("data"):
        cur = d[(d.horizons == CURRENT["horizons"]) & (d.threshold == CURRENT["threshold"]) & (d.every == CURRENT["every"])
                & (d.buffer == CURRENT["buffer"]) & (d.target_vol == CURRENT["target_vol"])]
        print(f"\n=== {name} - current settings ===")
        print(cur.drop(columns="data").to_string(index=False, formatters=pct))
        print("--- top 15 by worse period ---")
        print(d.sort_values("worst", ascending=False).head(15).drop(columns="data").to_string(index=False, formatters=pct))
        for col in ["horizons", "threshold", "every", "buffer", "target_vol"]:
            print(f"--- median by {col} ---")
            print(d.groupby(col)[["p1", "p2", "worst", "net", "max_dd", "orders_yr"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
