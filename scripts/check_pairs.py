"""
Vérifie sur Kraken (données publiques, sans clé) quelles paires existent pour
les cryptos de config.yaml : en EUR, et en direct contre BTC / ETH.
Affiche aussi la taille minimale d'ordre.

    python -m scripts.check_pairs
    python -m scripts.check_pairs --coins BTC,ETH,SOL,XRP,ADA,LINK
"""

import argparse

import ccxt

from bot.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--coins", help="liste à vérifier, ex. BTC,ETH,SOL")
    args = p.parse_args()
    cfg = load_config(args.config)
    coins = [c.strip().upper() for c in args.coins.split(",")] if args.coins else cfg.coins

    markets = ccxt.kraken().load_markets()
    print(f"{'Crypto':<8}{'/EUR':<10}{'/BTC':<10}{'/ETH':<10}{'min /EUR':>12}")
    for coin in coins:
        cells = []
        for quote in ("EUR", "BTC", "ETH"):
            m = markets.get(f"{coin}/{quote}")
            cells.append("oui" if m and m.get("active", True) else "-")
        m = markets.get(f"{coin}/EUR")
        mini = (m or {}).get("limits", {}).get("amount", {}).get("min")
        print(f"{coin:<8}{cells[0]:<10}{cells[1]:<10}{cells[2]:<10}{(mini or '-'):>12}")


if __name__ == "__main__":
    main()
