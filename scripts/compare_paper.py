"""
Paper trading vs backtest over the same period (see bot/compare.py).

    python -m scripts.compare_paper                    # from the config freeze / start of the paper run
    python -m scripts.compare_paper --start 2026-12-03

Needs the paper bot's own records (state/equity.csv, state/prices.csv) and
Kraken's public daily bars (no key). Also sent on Telegram every Monday and
with /compare.
"""

import argparse

import pandas as pd

from bot.compare import compare, comparison_text, daily_bars
from bot.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--state-dir", default="state", help="paper state folder")
    p.add_argument("--start", help="start date (default: config freeze or start of the paper run)")
    args = p.parse_args()

    from bot.market import KrakenMarket

    cfg = load_config(args.config)
    start = pd.Timestamp(args.start, tz="UTC") if args.start else None
    print(comparison_text(compare(cfg, args.state_dir, daily_bars(KrakenMarket(cfg), cfg.coins), start)))


if __name__ == "__main__":
    main()
