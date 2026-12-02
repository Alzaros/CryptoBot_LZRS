"""
Measure the real cost of each Kraken pair the bot can use (public data, no key).

For every pair between the coins of config.yaml, USDC, BTC and EUR, reads the
order book a few times and reports:
  - the half spread (gap between the mid price and the best bid / ask): what a
    market order pays on top of the fee;
  - the price impact of an order of --size EUR (walking the book);
  - Kraken's maker / taker fee for the pair.
Then prints a `pair_slippage:` block to paste under `costs:` in config.yaml,
so bot/routing.py picks routes with the real cost of each pair.

    python -m scripts.measure_spreads
    python -m scripts.measure_spreads --size 200 --samples 10
"""

import argparse
import time

import ccxt

from bot.config import load_config


def walk(levels, qty):
    """Average price to fill qty through the book levels [(price, amount), ...]."""
    left, cost = qty, 0.0
    for level in levels:  # Kraken levels are [price, amount, timestamp]
        price, amount = level[0], level[1]
        take = min(left, amount)
        cost += take * price
        left -= take
        if left <= 0:
            return cost / qty
    return None  # not enough depth


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--size", type=float, default=100, help="order size in EUR for the price impact")
    p.add_argument("--samples", type=int, default=5, help="order book reads per pair")
    args = p.parse_args()
    cfg = load_config(args.config)
    ex = ccxt.kraken({"enableRateLimit": True})
    markets = ex.load_markets()
    assets = {*cfg.coins, cfg.routing.cash, *cfg.routing.hubs, "EUR"}
    pairs = sorted(s for s, m in markets.items() if m.get("spot", True) and m["base"] in assets
                   and m["quote"] in assets and m.get("active", True) is not False)
    eur = {a: ex.fetch_ticker(f"{a}/EUR")["last"] for a in assets if a != "EUR"} | {"EUR": 1.0}

    print(f"{'Pair':<11}{'half spread':>12}{'impact':>9}{'maker':>8}{'taker':>8}")
    measured = {}
    for sym in pairs:
        base = markets[sym]["base"]
        qty = args.size / eur[base]
        spreads, impacts = [], []
        for _ in range(args.samples):
            book = ex.fetch_order_book(sym, limit=50)
            bid, ask = book["bids"][0][0], book["asks"][0][0]
            mid = (bid + ask) / 2
            spreads.append((ask - bid) / 2 / mid)
            buy, sell = walk(book["asks"], qty), walk(book["bids"], qty)
            if buy and sell:
                impacts.append(max(buy / mid - 1, 1 - sell / mid))
            time.sleep(1)
        half = sorted(spreads)[len(spreads) // 2]
        impact = sorted(impacts)[len(impacts) // 2] if impacts else float("nan")
        m = markets[sym]
        print(f"{sym:<11}{half:>12.3%}{impact:>9.3%}{(m.get('maker') or 0):>8.2%}{(m.get('taker') or 0):>8.2%}")
        measured[sym] = impact if impact == impact else half
    print("\n# Paste under `costs:` in config.yaml (median price impact of a "
          f"{args.size:.0f} EUR market order, measured {time.strftime('%Y-%m-%d')}):")
    print("  pair_slippage:")
    for sym, v in measured.items():
        print(f'    "{sym}": {round(max(v, 0.0001), 4)}')


if __name__ == "__main__":
    main()
