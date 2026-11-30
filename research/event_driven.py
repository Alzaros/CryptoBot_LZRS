"""Idée d'Alban : le bot surveille en continu (toutes les 30 min) et n'agit que
quand le signal est net. BTC seul, tout ou rien, rempli à l'ouverture suivante.

Deux familles :
  - "ema"     : achète quand le prix passe X % au-dessus de sa moyenne de N heures,
                vend quand il passe X % en dessous (la marge évite les allers-retours).
  - "cassure" : achète quand le prix dépasse son plus haut des N dernières heures,
                vend quand il casse son plus bas des N/2 dernières heures.
"""
import itertools
import numpy as np
import pandas as pd
from bot.backtest import curve_stats
from bot.data import load_prices

SPLIT = "2025-01-01"
COSTS = {"sans frais": 0.0, "maker 0,40 %": 0.0045, "taker 0,80 %": 0.009}

def sim(o, c, sig_in, sig_out, cost):
    """sig_in/sig_out: booléens à la clôture de chaque barre. Rempli à l'ouverture suivante."""
    cash, qty, inpos = 1.0, 0.0, False
    eq = np.empty(len(c)); n = 0
    for t in range(len(c)):
        eq[t] = cash + qty * c[t]
        if t == len(c) - 1: break
        if not inpos and sig_in[t]:
            qty = cash * (1 - cost) / o[t + 1]; cash = 0.0; inpos = True; n += 1
        elif inpos and sig_out[t]:
            cash = qty * o[t + 1] * (1 - cost); qty = 0.0; inpos = False; n += 1
    return eq, n

def main():
    o, c = load_prices(["BTC"], "30m", "bitstamp", "data")
    o, c = o["BTC"].loc["2021-06-01":], c["BTC"].loc["2021-06-01":]
    start = c.index.get_indexer([pd.Timestamp("2022-01-01", tz="UTC")], method="bfill")[0]
    rows = []
    def record(fam, p1, p2, eq_full, n_orders, costname):
        eq = pd.Series(eq_full[start:], index=c.index[start:])
        st = curve_stats(eq)
        years = (eq.index[-1] - eq.index[0]).days / 365.25
        w = lambda a, b=None: (eq.loc[a:b] if b else eq.loc[a:]).pipe(lambda x: x.iloc[-1] / x.iloc[0] - 1)
        rows.append(dict(frais=costname, famille=fam, param1=p1, param2=p2, ret=st["return"], max_dd=st["max_drawdown"],
                         sharpe=st["sharpe"], ordres_an=n_orders / years, p1=w(None, SPLIT), p2=w(SPLIT), last_3m=w("2026-09-01")))
    cv, ov = c.to_numpy(), o.to_numpy()
    for costname, cost in COSTS.items():
        for hours, band in itertools.product([12, 24, 72, 168, 480, 1200], [0.01, 0.02, 0.03, 0.05, 0.08]):
            ema = c.ewm(span=hours * 2, adjust=False).mean().to_numpy()
            r = cv / ema - 1
            eq, n = sim(ov, cv, r > band, r < -band, cost)
            # the orders made during the warm-up are counted too: negligible here
            record("ema", hours, band, eq, n, costname)
        for hours in [24, 48, 72, 168, 336, 720]:
            hi = c.rolling(hours * 2).max().shift(1).to_numpy()
            lo = c.rolling(hours).min().shift(1).to_numpy()
            eq, n = sim(ov, cv, cv > hi, cv < lo, cost)
            record("cassure", hours, hours // 2, eq, n, costname)
    df = pd.DataFrame(rows)
    df.to_csv("research/event_driven_results.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
    for k in COSTS:
        x = df[df.frais == k].sort_values("ret", ascending=False)
        print(f"\n=== {k} ===")
        print(x.head(10).round(3).to_string(index=False))
        print("médiane:", x[["ret", "max_dd", "ordres_an"]].median().round(3).to_dict())

if __name__ == "__main__":
    main()
