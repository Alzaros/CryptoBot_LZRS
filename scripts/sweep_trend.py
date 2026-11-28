"""
ROBUST settings search for all-or-nothing trend following ("jump" strategy,
momentum mode, per-coin safe mode).

Each setting is measured over two separate periods (by default 2022-2024 and
2025-today) and ranked by the WORSE of the two, not by the total. A good
setting must hold over both periods, and its neighbours (similar settings)
must be good too: otherwise it's luck.

    python -m scripts.sweep_trend --coins BTC
    python -m scripts.sweep_trend --coins BTC,ETH --split 2024-07-01

The drawdown guard is disabled during the search (we judge the strategy alone).
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from bot.backtest import run_backtest
from bot.config import load_config
from bot.data import load_prices
from scripts.sweep_common import report, summarize

TREND_EMA_H = [480, 720, 1200, 2400]  # long-term trend: 20, 30, 50, 100 days
EXIT = [0.02, 0.03, 0.05, 0.08]  # red light: X% below the trend
REENTER = [0.0, -0.02]  # green light: back above the trend, or 2% above it
EVERY_H = [0.5, 4, 24]  # decide every 30 min, 4 h or daily

_G = {}


def _init(cfg, opens, closes, split):
    _G.update(cfg=cfg, opens=opens, closes=closes, split=split)


def _run(combo):
    ema, ex, re, every = combo
    cfg = _G["cfg"].model_copy(deep=True)
    s = cfg.strategy
    s.mode, s.safe_mode, s.safe_scope = "momentum", True, "coin"
    s.market_ema_hours, s.safe_exit_below, s.safe_reenter_above = ema, ex, re
    s.decision_every_hours = every
    cfg.risk.max_drawdown = 0.999
    r = run_backtest(cfg, _G["opens"], _G["closes"])
    return {"trend_days": ema / 24, "exit": ex, "reenter": -re, "decision_h": every, **summarize(r, _G["split"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--coins", default="BTC")
    p.add_argument("--split", default="2025-01-01", help="date separating the two periods")
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg.strategy_type = "jump"
    cfg.coins = [x.strip().upper() for x in args.coins.split(",")]
    opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
    combos = list(itertools.product(TREND_EMA_H, EXIT, REENTER, EVERY_H))
    print(f"{len(combos)} settings to test on {', '.join(cfg.coins)}...")

    rows = []
    with ProcessPoolExecutor(os.cpu_count() or 1, initializer=_init, initargs=(cfg, opens, closes, args.split)) as ex:
        for i, row in enumerate(ex.map(_run, combos), 1):
            rows.append(row)
            print(f"\r{i}/{len(combos)}", end="", flush=True)
    print("\n")
    report(pd.DataFrame(rows), args.split, args.top, ["trend_days", "exit", "reenter", "decision_h"],
           f"sweep_trend_{'_'.join(cfg.coins)}.csv")


if __name__ == "__main__":
    main()
