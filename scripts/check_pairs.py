"""
Check on Kraken (public data, no key) which pairs exist for the coins of
config.yaml: against EUR, and directly against BTC / ETH / USDC
(crypto/crypto orders, see bot/routing.py).
Also shows the minimum order size.

    python -m scripts.check_pairs
    python -m scripts.check_pairs --coins BTC,ETH,SOL,XRP,ADA,LINK
"""

import argparse

import ccxt

from bot.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--coins", help="list to check, e.g. BTC,ETH,SOL")
    args = p.parse_args()
    cfg = load_config(args.config)
    coins = [c.strip().upper() for c in args.coins.split(",")] if args.coins else cfg.coins

    markets = ccxt.kraken().load_markets()
    print(f"{'Coin':<8}{'/EUR':<10}{'/BTC':<10}{'/ETH':<10}{'/USDC':<10}{'min size':>12}")
    for coin in coins:
        cells = []
        for quote in ("EUR", "BTC", "ETH", "USDC"):
            m = markets.get(f"{coin}/{quote}")
            cells.append("yes" if m and m.get("active", True) else "-")
        m = markets.get(f"{coin}/EUR")
        mini = (m or {}).get("limits", {}).get("amount", {}).get("min")
        print(f"{coin:<8}" + "".join(f"{c:<10}" for c in cells) + f"{(mini or '-'):>12}")


if __name__ == "__main__":
    main()
