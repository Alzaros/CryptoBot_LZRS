"""Signaux classiques de trader sur BTC, comparés à la stratégie actuelle.

BTC/USD Bitstamp, 2016 -> 11/2026. Tout ou rien (100 % BTC ou 100 % euros),
décision à la clôture de la bougie, exécution à l'ouverture suivante.
Frais : maker 0,40 % + 0,05 %, taker 0,80 % + 0,10 %.

    python -m research.trader_signals
"""
import numpy as np
import pandas as pd

from bot.backtest import curve_stats, run_backtest_weights
from bot.config import load_config
from bot.data import load_prices

START = "2016-01-01"
SPLIT = "2021-01-01"
COSTS = {"maker": 0.0045, "taker": 0.009}


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def sim(o, c, enter, exit_, cost, stop=None, take=None, max_days=None, bar_days=1.0):
    """enter/exit_: boolean Series at bar close. Optional stop / take-profit /
    time limit measured from the entry price, checked at each close."""
    idx = c.index
    o, c, en, ex = o.to_numpy(), c.to_numpy(), enter.to_numpy(), exit_.to_numpy()
    cash, qty, entry, held = 1.0, 0.0, 0.0, 0
    eq = np.empty(len(c))
    n = 0
    for t in range(len(c)):
        eq[t] = cash + qty * c[t]
        if t == len(c) - 1:
            break
        if qty == 0 and en[t]:
            qty, cash, entry, held, n = cash * (1 - cost) / o[t + 1], 0.0, o[t + 1], 0, n + 1
        elif qty > 0:
            held += 1
            r = c[t] / entry - 1
            out = ex[t] or (stop and r <= -stop) or (take and r >= take) or (max_days and held * bar_days >= max_days)
            if out:
                cash, qty, n = qty * o[t + 1] * (1 - cost), 0.0, n + 1
    return pd.Series(eq, index=idx), n


def main():
    o30, c30 = load_prices(["BTC"], "30m", "bitstamp", "data")
    c30, o30 = c30["BTC"], o30["BTC"]
    daily_c = c30.resample("1D").last().dropna()
    daily_o = o30.resample("1D").first().reindex(daily_c.index)
    h4_c = c30.resample("4h").last().dropna()
    h4_o = o30.resample("4h").first().reindex(h4_c.index)

    def signals(c):
        ema20, ema50, ema200 = (c.ewm(span=n, adjust=False).mean() for n in (20, 50, 200))
        r = rsi(c)
        hi20, lo10 = c.rolling(20).max().shift(1), c.rolling(10).min().shift(1)
        lo60 = c.rolling(60).min().shift(1)
        macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        sig = macd.ewm(span=9, adjust=False).mean()
        never = pd.Series(False, index=c.index)
        up = c > ema200
        return {
            "RSI : achète si < 30, revend si > 70": (r < 30, r > 70, {}),
            "RSI : achète si < 30, revend si > 50": (r < 30, r > 50, {}),
            "Creux RSI < 30 seulement si tendance longue haussière": (up & (r < 30), r > 60, {}),
            "Après chute de 10 % sous la moyenne 20 : achète, revend au retour": (c < ema20 * 0.9, c > ema20, {"stop": 0.15}),
            "Rebond sur support (plus bas 60 bougies) : +10 % / -5 %":
                ((c <= lo60 * 1.02) & (c > c.shift(1)), never, {"stop": 0.05, "take": 0.10}),
            "Cassure de résistance (plus haut 20) / sortie plus bas 10": (c > hi20, c < lo10, {}),
            "Croisement MACD": ((macd > sig) & (macd.shift(1) <= sig.shift(1)),
                                (macd < sig) & (macd.shift(1) >= sig.shift(1)), {}),
            "Croisement moyennes 20/50": ((ema20 > ema50) & (ema20.shift(1) <= ema50.shift(1)),
                                          (ema20 < ema50) & (ema20.shift(1) >= ema50.shift(1)), {}),
        }

    def row(name, tf, cname, eq, n):
        st = curve_stats(eq)
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        return dict(signal=name, bougies=tf, frais=cname, ret=st["return"], max_dd=st["max_drawdown"],
                    calmar=st["calmar"], ordres_an=n / yrs,
                    p1=eq.loc[:SPLIT].iloc[-1] / eq.iloc[0] - 1, p2=eq.iloc[-1] / eq.loc[SPLIT:].iloc[0] - 1)

    rows = []
    for tf, c, o, bd in [("jour", daily_c, daily_o, 1.0), ("4h", h4_c, h4_o, 1 / 6)]:
        for name, (en, ex, kw) in signals(c).items():
            for cname, cost in COSTS.items():
                eq, n = sim(o, c, en, ex, cost, bar_days=bd, **kw)
                rows.append(row(name, tf, cname, eq.loc[START:], n))

    cfg = load_config("config.yaml")
    cfg.strategy_type, cfg.coins = "ensemble", ["BTC"]
    cfg.ensemble.rebalance_threshold = 0.2
    cfg.risk.max_drawdown, cfg.risk.emergency_drop = 0.999, None
    for cname, cost in COSTS.items():
        cfg.costs.fee_rate, cfg.costs.slippage = cost, 0.0
        r = run_backtest_weights(cfg, o30.loc["2015-01-01":].to_frame(), c30.loc["2015-01-01":].to_frame())
        eq = r.equity.loc[START:]
        rows.append(row("BOT ACTUEL (tendance, 1x/jour)", "jour", cname, eq,
                        sum(t.time >= eq.index[0] for t in r.trades)))
    rows.append(row("GARDER DU BTC", "-", "-", daily_c.loc[START:], 0))
    df = pd.DataFrame(rows)
    df.to_csv("research/trader_signals.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    print(df.sort_values(["frais", "calmar"], ascending=[True, False]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
