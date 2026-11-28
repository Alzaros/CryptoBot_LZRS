"""
Télécharge l'historique des prix pour toutes les cryptos de config.yaml.

Exemples :
    python -m scripts.download_data                      # Binance, depuis 2022
    python -m scripts.download_data --start 2021-01-01
    python -m scripts.download_data --source kraken      # 15 derniers jours Kraken

Aucune clé API n'est utilisée : ce sont des données publiques.
"""

import argparse
from datetime import date

from bot import data
from bot.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", choices=["binance", "kraken"], default="binance")
    p.add_argument("--start", default="2022-01-01", help="date de début (Binance uniquement)")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()

    cfg = load_config(args.config)
    for coin in cfg.coins:
        print(f"{coin} ({args.source})...")
        if args.source == "binance":
            df = data.download_binance(coin, cfg.timeframe, date.fromisoformat(args.start))
        else:
            df = data.download_kraken(coin, cfg.quote, cfg.timeframe)
        path = data.csv_path(args.data_dir, args.source, coin, cfg.timeframe)
        data.save(df, path)
        print(f"  -> {len(df)} bougies dans {path}")


if __name__ == "__main__":
    main()
