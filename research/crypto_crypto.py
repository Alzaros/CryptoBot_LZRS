"""Trading crypto/crypto instead of going back through EUR: is it worth it,
fees AND tax included?

Same ensemble strategy as the bot (config.yaml), daily bars (CoinMetrics
reference prices, github.com/coinmetrics/data, converted to EUR with the
ECB/FRED rate from github.com/datasets/exchange-rates). Every order pays the
0.40% maker fee + 0.10% slippage (0.20% on crypto/crypto pairs, less liquid).
Orders go through bot/routing.py, the same code as the bot.

Inflation: results are also shown in real terms (today's euros), deflated by
French consumer price inflation (World Bank, github.com/datasets/cpi; years
without data reuse the last known rate). "Hold EUR" = cash kept in euros.

Variants:
  A  EUR         the old bot: everything goes through EUR (sell, then buy).
  B  EUR+swaps   cash in EUR, but a coin that shrinks pays directly for one
                 that grows (ETH/BTC, SOL/BTC...), through BTC if no direct pair.
  C  USDC        cash in USDC instead of EUR: the bot never touches EUR;
                 direct pair, otherwise through BTC.
  D  BTC         cash in BTC: always invested in crypto, the other coins
                 follow their trend against BTC (ETH/BTC...).

Tax (France, individual): 30% flat tax on gains from sales to EUR only,
global portfolio formula (art. 150 VH bis: gain = sale price - total
acquisition price x sale price / global portfolio value). Paid every year end
(taken from the portfolio), losses only offset within the year. At the end,
everything is sold to EUR and taxed: "net" is what is really left.
The 305 EUR/year sales exemption is ignored.

    python -m research.crypto_crypto <coinmetrics csv dir> <exchange-rates daily.csv> <cpi.csv> [start]

start defaults to 2021-01-01 (the 200-day trends warm up on the earlier data).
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
# Real Kraken pairs (python -m scripts.check_pairs on the VPS, 2026-12-02).
# No TRX/USDC: TRX goes through BTC.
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


def simulate(cfg, prices: pd.DataFrame, coins, cash: str, hubs, swaps: bool, start: str, tax_rate: float = TAX,
             thr_factor: float | None = 0.8, timeframe: str = "1d", with_equity: bool = False,
             strategy_cls=EnsembleStrategy):
    """prices: EUR price of every asset (coins, USDC, EUR). Returns a dict of results."""
    cfg = cfg.model_copy(deep=True)
    cfg.coins, cfg.timeframe = list(coins), timeframe
    if thr_factor is not None:
        cfg.ensemble.rebalance_threshold = thr_factor / len(coins)
    strat = strategy_cls(cfg)
    cost = default_leg_cost(cfg.costs.fee_rate, cfg.costs.slippage, cfg.costs.direct_slippage,
                            per_pair=cfg.costs.pair_slippage)
    pairs = PAIRS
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

    cash_sum = 0.0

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
            cash_sum += bal[cash] * p[cash] / equity[-1] if cash not in coins else 0.0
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
    out = dict(net=net / CAPITAL - 1, net_yr=(net / CAPITAL) ** (1 / yrs) - 1,
                max_dd=(eq / eq.cummax() - 1).min(), orders_yr=n_orders / yrs, fees=fees / CAPITAL,
                taxes_paid=(taxes + final_tax) / CAPITAL, taxed_sales_yr=taxable_sales / yrs / CAPITAL)
    out["cash_time"] = cash_sum / len(eq)
    if with_equity:
        out["equity"] = eq
    return out


def hold_btc(prices, start):
    p = prices["BTC"].loc[start:]
    keep = 1 - 0.005
    v = CAPITAL * keep * p / p.iloc[0]
    net = v.iloc[-1] - TAX * max(0.0, v.iloc[-1] - CAPITAL)
    yrs = (p.index[-1] - p.index[0]).days / 365.25
    return dict(gross=v.iloc[-1] / CAPITAL - 1, gross_yr=(v.iloc[-1] / CAPITAL) ** (1 / yrs) - 1, net=net / CAPITAL - 1, net_yr=(net / CAPITAL) ** (1 / yrs) - 1,
                max_dd=(v / v.cummax() - 1).min(), orders_yr=0, fees=0.005, taxes_paid=(v.iloc[-1] - net) / CAPITAL,
                taxed_sales_yr=0.0)


def price_level(cpi_file: Path, start, end, country: str = "FRA") -> float:
    """How much prices rose between two dates (1.20 = +20%), from yearly
    inflation rates; a year without data reuses the last known rate."""
    d = pd.read_csv(cpi_file)
    rates = d[d["Country Code"] == country].set_index("Year")["CPI"] / 100
    level, t = 1.0, pd.Timestamp(start)
    end = pd.Timestamp(end)
    while t < end:
        nxt = min(pd.Timestamp(year=t.year + 1, month=1, day=1, tz=t.tz), end)
        r = rates.get(t.year, rates.iloc[-1])
        level *= (1 + r) ** ((nxt - t).days / 365.25)
        t = nxt
    return level


def add_real(row: dict, level: float, yrs: float) -> dict:
    real = (1 + row["net"]) / level
    return row | dict(real_net=real - 1, real_net_yr=real ** (1 / yrs) - 1)


def main():
    src, fx, cpi = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    start = sys.argv[4] if len(sys.argv) > 4 else "2021-01-01"
    cfg = load_config("config.yaml")
    cfg.strategy_type = "ensemble"
    pd.set_option("display.width", 200)
    # SOL: no CoinMetrics history (only since May 2026), so it is left out.
    for coins in (["BTC", "ETH", "XRP", "TRX"], ["BTC", "ETH", "XRP"]):
        prices = load(src, fx, coins)
        alts = [c for c in coins if c != "BTC"]
        variants = {
            "A  EUR (before)": (coins, "EUR", [], False),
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
            for label, px in ((name, prices),) + (((name + " no EUR/USD", no_fx),) if v[1] == "USDC" else ()):
                gross = simulate(cfg, px, *v, start, tax_rate=0.0)
                taxed = simulate(cfg, px, *v, start)
                taxed["max_dd"] = gross["max_dd"]  # paying the tax is not a market drawdown
                rows[label] = dict(gross=gross["net"], gross_yr=gross["net_yr"]) | taxed
        rows["Hold BTC"] = hold_btc(prices, start)
        rows["Hold EUR (cash)"] = dict(gross=0.0, gross_yr=0.0, net=0.0, net_yr=0.0, max_dd=0.0, orders_yr=0,
                                       fees=0.0, taxes_paid=0.0, taxed_sales_yr=0.0)
        end = prices.index[-1]
        level = price_level(cpi, pd.Timestamp(start, tz="UTC"), end)
        yrs = (end - pd.Timestamp(start, tz="UTC")).days / 365.25
        rows = {k: add_real(v, level, yrs) for k, v in rows.items()}
        df = pd.DataFrame(rows).T
        print(f"\n{'/'.join(coins)} : {start} -> {end.date()} (tax {TAX:.0%}, capital {CAPITAL:.0f} EUR, "
              f"French inflation {level - 1:+.0%})")
        print(df.to_string(formatters={k: "{:+.0%}".format for k in df.columns if k != "orders_yr"}
                           | {"orders_yr": "{:.0f}".format}))
        df.to_csv(f"research/crypto_crypto_{len(coins)}coins.csv")


if __name__ == "__main__":
    main()
