"""Méthodes des articles envoyés par Alban (Cryptoast, IG), pas encore testées :
  - croix d'or / croix de la mort (moyennes 50 et 200 jours) ;
  - DCA : investir le capital en 24 versements hebdomadaires, puis garder.
Comparées au bot actuel et à l'achat en une fois, sur BTC.
Pour le DCA : on part de chaque début de mois 2017 -> 2024 et on regarde le
résultat 2 ans plus tard (meilleur, médian, pire cas).

    python -m research.article_methods
"""
import numpy as np
import pandas as pd

from bot.backtest import curve_stats, run_backtest_weights
from bot.config import load_config
from bot.data import load_prices
from research.trader_signals import sim

COST = 0.0045  # maker + slippage


def main():
    o30, c30 = load_prices(["BTC"], "30m", "bitstamp", "data")
    c30, o30 = c30["BTC"], o30["BTC"]
    c = c30.resample("1D").last().dropna()
    o = o30.resample("1D").first().reindex(c.index)

    e50, e200 = c.rolling(50).mean(), c.rolling(200).mean()
    gold = (e50 > e200) & (e50.shift(1) <= e200.shift(1))
    death = (e50 < e200) & (e50.shift(1) >= e200.shift(1))
    eq, n = sim(o, c, gold, death, COST)
    eq = eq.loc["2016-01-01":]
    st = curve_stats(eq)
    print(f"Croix d'or 50/200 : {st['return']:+.0%}, pire chute {st['max_drawdown']:+.0%}, "
          f"{n / 10.9:.1f} ordres/an, calmar {st['calmar']:.2f}")

    cfg = load_config("config.yaml")
    cfg.strategy_type, cfg.coins = "ensemble", ["BTC"]
    cfg.ensemble.rebalance_threshold = 0.2
    cfg.risk.max_drawdown, cfg.risk.emergency_drop = 0.999, None
    bot = run_backtest_weights(cfg, o30.loc["2015-01-01":].to_frame(), c30.loc["2015-01-01":].to_frame())
    beq = bot.equity.resample("1D").last().reindex(c.index).ffill()

    rows = []
    for start in pd.date_range("2017-01-01", "2024-11-01", freq="MS", tz="UTC"):
        end = start + pd.DateOffset(years=2)
        px = c.loc[start:end]
        buys = px.iloc[::7].iloc[:24]  # one buy a week, 24 weeks
        qty = ((1 / 24) * (1 - COST) / buys).sum()
        dca = qty * px.iloc[-1] - 1
        lump = (1 - COST) * px.iloc[-1] / px.iloc[0] - 1
        b = beq.loc[start:end]
        rows.append(dict(start=start.date(), dca=dca, lump=lump, bot=b.iloc[-1] / b.iloc[0] - 1))
    df = pd.DataFrame(rows)
    print("\nRésultat 2 ans après le départ (96 départs, chaque mois 2017 -> 2024) :")
    print(df[["dca", "lump", "bot"]].describe(percentiles=[0.1, 0.5]).loc[["min", "10%", "50%", "mean", "max"]].round(2))
    print("part des départs en perte :", (df[["dca", "lump", "bot"]] < 0).mean().round(2).to_dict())


if __name__ == "__main__":
    main()
