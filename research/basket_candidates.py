"""Which coins to add to the basket? Current ensemble strategy, daily bars
(CoinMetrics reference prices, github.com/coinmetrics/data), Kraken maker fee
0.40% + 0.10%.

The rebalance threshold is scaled (0.8 / number of coins): with 4 coins it is
the current 0.20; with more coins, 0.20 would block every order (a coin weighs
at most 1/n).

    python -m research.basket_candidates <coinmetrics csv dir>
"""
import itertools
import sys
from pathlib import Path

import pandas as pd

from bot.backtest import curve_stats, run_backtest_weights
from bot.config import load_config

START, SPLIT, END = "2018-01-01", "2022-01-01", None


def load(src: Path, coins):
    closes = {}
    for c in coins:
        d = pd.read_csv(src / f"{c.lower()}.csv", usecols=["time", "PriceUSD"]).dropna()
        closes[c] = d.set_index(pd.to_datetime(d.time, utc=True))["PriceUSD"]
    c = pd.DataFrame(closes)[coins].dropna()
    o = c.shift(1)  # daily reference price: the next day's "open" = today's close
    return o.iloc[1:], c.iloc[1:]


def run(cfg, o, c, coins, warm="2017-06-01"):
    cfg = cfg.model_copy(deep=True)
    cfg.coins, cfg.timeframe = list(coins), "1d"
    cfg.ensemble.rebalance_threshold = 0.8 / len(coins)
    cfg.risk.max_drawdown, cfg.risk.emergency_drop = 0.999, None
    r = run_backtest_weights(cfg, o[list(coins)].loc[warm:], c[list(coins)].loc[warm:])
    eq = r.equity.loc[START:END]
    st = curve_stats(eq)
    p = lambda a, b=None: (eq.loc[a:b] if b else eq.loc[a:]).pipe(lambda x: x.iloc[-1] / x.iloc[0] - 1)
    n = sum(t.time >= pd.Timestamp(START, tz="UTC") for t in r.trades)
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return dict(basket="/".join(coins), ret=st["return"], max_dd=st["max_drawdown"], calmar=st["calmar"],
                sharpe=st["sharpe"], p1=p(None, SPLIT), p2=p(SPLIT), orders_yr=n / yrs)


def main():
    src = Path(sys.argv[1])
    cfg = load_config("config.yaml")
    cfg.strategy_type = "ensemble"
    cands = ["ADA", "BCH", "DOGE", "ETC", "LINK", "LTC", "XLM", "TRX", "XTZ"]
    base = ["BTC", "ETH", "XRP"]
    o, c = load(src, base + cands)
    rows = [run(cfg, o, c, ["BTC"]), run(cfg, o, c, base)]
    rows += [run(cfg, o, c, base + [x]) for x in cands]
    rows.append(run(cfg, o, c, ["BTC", "ETH"]))
    rows.append(run(cfg, o, c, base + ["LTC", "LINK", "ADA"]))
    rows.append(run(cfg, o, c, base + cands))
    df = pd.DataFrame(rows)
    btc = c["BTC"].loc[START:END]
    s = curve_stats(btc)
    df.loc[len(df)] = dict(basket="HOLD BTC", ret=s["return"], max_dd=s["max_drawdown"], calmar=s["calmar"],
                           sharpe=s["sharpe"], p1=btc.loc[:SPLIT].iloc[-1] / btc.iloc[0] - 1,
                           p2=btc.iloc[-1] / btc.loc[SPLIT:].iloc[0] - 1, orders_yr=0)
    df.to_csv("research/basket_candidates.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{START} -> {c.index[-1].date()}  (p1 = -> {SPLIT}, p2 = {SPLIT} ->)")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
