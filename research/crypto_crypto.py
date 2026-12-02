"""Trader en crypto/crypto au lieu de repasser par l'euro : est-ce rentable,
frais ET impôt compris ?

Même stratégie ensemble que le bot (config.yaml), bougies journalières
(prix de référence CoinMetrics, github.com/coinmetrics/data, convertis en EUR
avec le taux BCE/FRED de github.com/datasets/exchange-rates). Chaque ordre
paie 0,40 % de frais maker + 0,10 % de glissement (0,20 % sur les paires
crypto/crypto, moins liquides). Les ordres passent par bot/routing.py, le même
code que le bot.

Variantes :
  A  EUR         le bot actuel : tout passe par l'euro (vente puis achat).
  B  EUR+swaps   liquidités en EUR, mais une crypto qui baisse finance
                 directement celle qui monte (ETH/BTC, SOL/BTC...), via BTC
                 s'il n'y a pas de paire directe.
  C  USDC        liquidités en USDC au lieu d'EUR : le bot ne touche jamais
                 l'euro ; paire directe, sinon via BTC.
  D  BTC         liquidités en BTC : toujours investi en crypto, les autres
                 cryptos suivent leur tendance face au BTC (ETH/BTC...).

Impôt (France, particulier) : flat tax 30 % sur les plus-values des ventes
vers l'euro uniquement, formule du portefeuille global (art. 150 VH bis :
plus-value = prix de vente - prix d'acquisition total x prix de vente /
valeur globale du portefeuille). Payé chaque fin d'année (pris sur le
portefeuille), pertes compensées dans l'année seulement. À la fin, tout est
vendu en EUR et imposé : "net en poche" compare ce qui reste vraiment.
Seuil d'exonération de 305 EUR de ventes par an ignoré.

    python -m research.crypto_crypto <dossier des csv coinmetrics> <daily.csv taux de change>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bot.config import load_config
from bot.ensemble import EnsembleStrategy, needs_rebalance
from bot.routing import default_leg_cost, plan

TAX = 0.30
CAPITAL = 1000.0
MIN_ORDER = 5.0
# Paires Kraken supposées (à vérifier avec python -m scripts.check_pairs ;
# le bot lit la vraie liste chez Kraken au démarrage).
PAIRS = {(c, "EUR") for c in ["BTC", "ETH", "SOL", "XRP", "TRX", "USDC"]}
PAIRS |= {(c, "BTC") for c in ["ETH", "SOL", "XRP", "TRX"]}
PAIRS |= {(c, "ETH") for c in ["SOL", "XRP", "TRX"]}
PAIRS |= {(c, "USDC") for c in ["BTC", "ETH", "SOL", "XRP"]}


def load(src: Path, fx_file: Path, coins):
    closes = {}
    for c in coins:
        d = pd.read_csv(src / f"{c.lower()}.csv")
        col = "PriceUSD" if "PriceUSD" in d else "ReferenceRateUSD"  # SOL only has the latter
        d = d[["time", col]].dropna()
        closes[c] = d.set_index(pd.to_datetime(d.time, utc=True))[col]
    fx = pd.read_csv(fx_file)
    fx = fx[fx.Country == "Euro"]
    eur_per_usd = pd.Series(fx["Exchange rate"].to_numpy(), index=pd.to_datetime(fx.Date, utc=True))
    df = pd.DataFrame(closes)
    df["FX"] = eur_per_usd
    df["FX"] = df["FX"].ffill()
    df = df.dropna()
    usdc = 1.0  # USDC pegged to 1 USD (no CoinMetrics price for it)
    eur = df[coins].mul(df["FX"], axis=0)
    eur["USDC"] = usdc * df["FX"]
    eur["EUR"] = 1.0
    return eur


def simulate(cfg, prices: pd.DataFrame, coins, cash: str, hubs, swaps: bool, start: str, tax_rate: float = TAX):
    """prices: EUR price of every asset (coins, USDC, EUR). Returns a dict of results."""
    cfg = cfg.model_copy(deep=True)
    cfg.coins, cfg.timeframe = list(coins), "1d"
    cfg.ensemble.rebalance_threshold = 0.8 / len(coins)
    strat = EnsembleStrategy(cfg)
    cost = default_leg_cost(cfg.costs.fee_rate, cfg.costs.slippage, cfg.costs.direct_slippage)
    pairs = PAIRS if swaps else {p for p in PAIRS if p[1] == "EUR"}
    via_cash = None if swaps else cash
    signal = prices[coins].div(prices[cash], axis=0) if cash == "BTC" else prices[coins]

    bal = {a: 0.0 for a in prices.columns}
    bal["EUR"] = CAPITAL
    acq = 0.0           # total acquisition price (EUR) of the crypto held, for the tax
    year_gain = 0.0
    taxes = fees = taxable_sales = 0.0
    n_orders = 0
    equity, times = [], []
    started = False
    year = None

    def value(p):
        return sum(q * p[a] for a, q in bal.items() if q)

    def execute(legs, p):
        nonlocal acq, year_gain, fees, taxable_sales, n_orders
        for leg in legs:
            v = min(leg.value, bal[leg.src] * p[leg.src])
            if v < 1e-9:
                continue
            c = cost(leg.pair)
            if leg.dst == "EUR":  # taxable: sale of crypto for euros
                crypto_value = value(p) - bal["EUR"]
                proceeds = v * (1 - c)
                part = acq * proceeds / crypto_value if crypto_value > 0 else 0.0
                year_gain += proceeds - part
                acq -= part
                taxable_sales += proceeds
            if leg.src == "EUR":
                acq += v
            bal[leg.src] -= v / p[leg.src]
            bal[leg.dst] += v * (1 - c) / p[leg.dst]
            fees += v * c
            n_orders += 1

    for t, ts in enumerate(prices.index):
        p = prices.iloc[t]
        if year is not None and ts.year != year and started:  # tax of the year just ended
            tax = tax_rate * max(0.0, year_gain)
            if tax:
                k = 1 - tax / value(p)
                for a in bal:
                    bal[a] *= k
                acq *= k
                taxes += tax
            year_gain = 0.0
        year = ts.year
        strat.on_bar(signal.iloc[t].to_numpy(), ts)
        if not started and ts >= pd.Timestamp(start, tz="UTC"):
            started = True
            if cash != "EUR":  # put the starting euros in the cash asset
                execute(plan({"EUR": -CAPITAL, cash: CAPITAL}, pairs | {("USDC", "EUR")}, ["BTC"], cost), p)
        if started:
            equity.append(value(p))
            times.append(ts)
        if not (started and strat.ready and strat.is_decision_bar) or t == len(prices) - 1:
            continue
        total = value(p)
        current = np.array([bal[c] * p[c] / total for c in coins])
        target, _ = strat.target_weights()
        if not needs_rebalance(target, current, cfg.ensemble.rebalance_threshold):
            continue
        deltas = {c: target[i] * total - bal[c] * p[c] for i, c in enumerate(coins)}
        for a in bal:  # anything else (dust, other cash) goes back to the cash asset
            if a not in coins and a != cash and bal[a] * p[a] >= MIN_ORDER:
                deltas[a] = -bal[a] * p[a]
        deltas[cash] = -sum(deltas.values())
        execute(plan(deltas, pairs, hubs, cost, MIN_ORDER, via_cash), p)

    eq = pd.Series(equity, index=times)
    final = eq.iloc[-1]
    crypto_value = final - bal["EUR"]
    final_tax = tax_rate * max(0.0, year_gain + crypto_value - acq)
    net = final - final_tax
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return dict(net=net / CAPITAL - 1, net_yr=(net / CAPITAL) ** (1 / yrs) - 1,
                max_dd=(eq / eq.cummax() - 1).min(), orders_yr=n_orders / yrs, fees=fees / CAPITAL,
                taxes_paid=(taxes + final_tax) / CAPITAL, taxed_sales_yr=taxable_sales / yrs / CAPITAL)


def hold_btc(prices, start):
    p = prices["BTC"].loc[start:]
    keep = 1 - 0.005
    v = CAPITAL * keep * p / p.iloc[0]
    net = v.iloc[-1] - TAX * max(0.0, v.iloc[-1] - CAPITAL)
    yrs = (p.index[-1] - p.index[0]).days / 365.25
    return dict(gross=v.iloc[-1] / CAPITAL - 1, gross_yr=(v.iloc[-1] / CAPITAL) ** (1 / yrs) - 1, net=net / CAPITAL - 1, net_yr=(net / CAPITAL) ** (1 / yrs) - 1,
                max_dd=(v / v.cummax() - 1).min(), orders_yr=0, fees=0.005, taxes_paid=(v.iloc[-1] - net) / CAPITAL,
                taxed_sales_yr=0.0)


def main():
    src, fx = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = load_config("config.yaml")
    cfg.strategy_type = "ensemble"
    pd.set_option("display.width", 200)
    # SOL: no CoinMetrics history (only since May 2026), so it is left out.
    for coins, start in ((["BTC", "ETH", "XRP", "TRX"], "2019-01-15"), (["BTC", "ETH", "XRP"], "2018-01-01")):
        prices = load(src, fx, coins)
        alts = [c for c in coins if c != "BTC"]
        variants = {
            "A  EUR (actuel)": (coins, "EUR", [], False),
            "B  EUR + swaps": (coins, "EUR", ["BTC", "ETH"], True),
            "C  USDC": (coins, "USDC", ["BTC", "ETH"], True),
            "D  BTC": (alts, "BTC", ["ETH"], True),
        }
        # Same as C, but USDC worth exactly 1 EUR: isolates the tax effect from
        # the EUR/USD moves (holding USDC = holding dollars).
        no_fx = prices.copy()
        no_fx["USDC"] = 1.0
        rows = {}
        for name, v in variants.items():
            for label, px in ((name, prices),) + (((name + " sans €/$", no_fx),) if v[1] == "USDC" else ()):
                gross = simulate(cfg, px, *v, start, tax_rate=0.0)
                taxed = simulate(cfg, px, *v, start)
                taxed["max_dd"] = gross["max_dd"]  # paying the tax is not a market drawdown
                rows[label] = dict(gross=gross["net"], gross_yr=gross["net_yr"]) | taxed
        rows["Garder du BTC"] = hold_btc(prices, start)
        df = pd.DataFrame(rows).T
        print(f"\n{'/'.join(coins)} : {start} -> {prices.index[-1].date()} (impôt {TAX:.0%}, capital {CAPITAL:.0f} EUR)")
        print(df.to_string(formatters={k: "{:+.0%}".format for k in df.columns if k != "orders_yr"}
                           | {"orders_yr": "{:.0f}".format}))
        df.to_csv(f"research/crypto_crypto_{len(coins)}coins.csv")


if __name__ == "__main__":
    main()
