"""
Measure the real cost of each Kraken pair the bot can use (public data, no key).

For every pair between the coins of config.yaml, USDC, BTC and EUR, reads the
order book a few times and reports:
  - the half spread (gap between the mid price and the best bid / ask): what a
    market order pays on top of the fee;
  - the price impact of an order of --size EUR (walking the book);
  - YOUR maker / taker fee for the pair, read from your account when
    KRAKEN_API_KEY / KRAKEN_API_SECRET are in .env (TradeVolume, needs the
    "Query funds" permission). Without a key, "-" is shown: the public data
    only has ccxt's built-in defaults (0.16% / 0.26%), which are NOT the
    current Kraken Pro rates (tier 1 is 0.40% / 0.80%, kraken.com/pro/fees).
Then prints a `pair_slippage:` block to paste under `costs:` in config.yaml,
so bot/routing.py picks routes with the real cost of each pair.

    python -m scripts.measure_spreads
    python -m scripts.measure_spreads --size 200 --samples 10
"""

import argparse
import os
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
    from bot.live import load_env

    load_env()
    key, secret = os.getenv("KRAKEN_API_KEY"), os.getenv("KRAKEN_API_SECRET")
    ex = ccxt.kraken({"enableRateLimit": True, **({"apiKey": key, "secret": secret} if key and secret else {})})
    markets = ex.load_markets()
    fees = {}
    assets = {*cfg.coins, cfg.routing.cash, *cfg.routing.hubs, "EUR"}
    pairs = sorted(s for s, m in markets.items() if m.get("spot", True) and m["base"] in assets
                   and m["quote"] in assets and m.get("active", True) is not False)
    if key and secret:
        for sym in pairs:
            try:
                fees[sym] = ex.fetch_trading_fee(sym)
            except Exception as e:  # noqa: BLE001 - e.g. the key lacks "Query funds"
                print(f"Could not read your fees from Kraken ({type(e).__name__}): {e}")
                break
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
        f = fees.get(sym) or {}
        mk = f"{f['maker']:.2%}" if f.get("maker") is not None else "-"
        tk = f"{f['taker']:.2%}" if f.get("taker") is not None else "-"
        print(f"{sym:<11}{half:>12.3%}{impact:>9.3%}{mk:>8}{tk:>8}")
        measured[sym] = impact if impact == impact else half
    makers = sorted({f["maker"] for f in fees.values() if f.get("maker") is not None and f.get("symbol") in measured})
    if makers:
        print(f"\n# Your maker fee: {', '.join(f'{m:.2%}' for m in makers)} -> set costs.fee_rate to {max(makers)}")
    print("\n# Paste under `costs:` in config.yaml (median price impact of a "
          f"{args.size:.0f} EUR market order, measured {time.strftime('%Y-%m-%d')}):")
    print("  pair_slippage:")
    for sym, v in measured.items():
        print(f'    "{sym}": {round(max(v, 0.0001), 4)}')


if __name__ == "__main__":
    main()
