"""Règles Grayscale ("The Trend Is Your Friend", 2023) et "cœur + tendance",
comparées au bot actuel, BTC 2016 -> 11/2026, frais maker.

  - BTC tant que le prix > moyenne 50 j, sinon euros ;
  - croisement des moyennes 20 j / 100 j ;
  - cœur : 1/3 du capital toujours en BTC, 2/3 gérés par le bot (sans rééquilibrage).

    python -m research.grayscale_core
"""
import pandas as pd

from bot.backtest import curve_stats, run_backtest_weights
from bot.config import load_config
from bot.data import load_prices
from research.trader_signals import sim

COST = 0.0045


def main():
    o30, c30 = load_prices(["BTC"], "30m", "bitstamp", "data")
    c30, o30 = c30["BTC"], o30["BTC"]
    c = c30.resample("1D").last().dropna()
    o = o30.resample("1D").first().reindex(c.index)
    out = {}
    s50 = c.rolling(50).mean()
    out["Grayscale : prix > moyenne 50 j"] = sim(o, c, c > s50, c < s50, COST)
    s20, s100 = c.rolling(20).mean(), c.rolling(100).mean()
    out["Grayscale : croisement 20/100"] = sim(o, c, s20 > s100, s20 < s100, COST)
    cfg = load_config("config.yaml")
    cfg.strategy_type, cfg.coins = "ensemble", ["BTC"]
    cfg.ensemble.rebalance_threshold = 0.2
    cfg.risk.max_drawdown, cfg.risk.emergency_drop = 0.999, None
    r = run_backtest_weights(cfg, o30.loc["2015-01-01":].to_frame(), c30.loc["2015-01-01":].to_frame())
    bot = r.equity.resample("1D").last().reindex(c.index).ffill()
    out["Bot actuel"] = (bot, len(r.trades))
    start = "2016-01-01"
    b = bot.loc[start:] / bot.loc[start:].iloc[0]
    h = c.loc[start:] / c.loc[start:].iloc[0]
    out["Cœur 1/3 BTC + 2/3 bot"] = (h / 3 + 2 * b / 3, len(r.trades))
    out["Garder du BTC"] = (c, 0)
    rows = []
    for k, (eq, n) in out.items():
        eq = eq.loc[start:]
        st = curve_stats(eq)
        rows.append(dict(methode=k, ret=st["return"], max_dd=st["max_drawdown"], calmar=st["calmar"],
                         depuis_2021=eq.iloc[-1] / eq.loc["2021-01-01":].iloc[0] - 1, ordres_an=n / 10.9))
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
