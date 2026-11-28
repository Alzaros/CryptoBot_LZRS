"""
Download price history for every coin in config.yaml (or a custom list).

Examples:
    python -m scripts.download_data                       # Binance, since 2022
    python -m scripts.download_data --start 2021-01-01
    python -m scripts.download_data --coins BTC,ETH,SOL,XRP,ADA,DOT,LINK,LTC,AVAX,DOGE,ATOM,BCH
    python -m scripts.download_data --source kraken       # last 15 days from Kraken

No API key is used: this is public data.
"""

import argparse
from datetime import date

from bot import data
from bot.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", choices=["binance", "kraken"], default="binance")
    p.add_argument("--start", default="2022-01-01", help="start date (Binance only)")
    p.add_argument("--coins", help="comma-separated list, overrides config.yaml")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()

    cfg = load_config(args.config)
    coins = [c.strip().upper() for c in args.coins.split(",")] if args.coins else cfg.coins
    for coin in coins:
        path = data.csv_path(args.data_dir, args.source, coin, cfg.timeframe)
        print(f"{coin} ({args.source})...")
        if args.source == "binance":
            df = data.download_binance(coin, cfg.timeframe, date.fromisoformat(args.start))
        else:
            df = data.download_kraken(coin, cfg.quote, cfg.timeframe)
        data.save(df, path)
        print(f"  -> {len(df)} bars saved to {path}")


if __name__ == "__main__":
    main()
