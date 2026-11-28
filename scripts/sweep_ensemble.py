"""
ROBUST settings search for the "ensemble" trend strategy.

Same principle as sweep_trend: results measured over two separate periods,
ranked by the WORSE of the two against holding BTC.

    python -m scripts.sweep_ensemble --coins BTC
    python -m scripts.sweep_ensemble --coins BTC,ETH,SOL,XRP
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from bot.backtest import run_backtest_weights
from bot.config import load_config
from bot.data import load_prices
from scripts.sweep_common import report, summarize

HORIZONS = {"short": [5, 10, 20, 50], "medium": [10, 20, 50, 100], "long": [20, 50, 100, 200]}
TARGET_VOL = [None, 0.5, 0.8]
THRESHOLD = [0.1, 0.2, 0.3]
EVERY_H = [4, 24]
BUFFER = [0.0, 0.02]

_G = {}


def _init(cfg, opens, closes, split):
    _G.update(cfg=cfg, opens=opens, closes=closes, split=split)


def _run(combo):
    hname, vol, thr, every, buf = combo
    cfg = _G["cfg"].model_copy(deep=True)
    e = cfg.ensemble
    e.horizons_days, e.target_vol, e.rebalance_threshold = HORIZONS[hname], vol, thr
    e.decision_every_hours, e.buffer = every, buf
    cfg.risk.max_drawdown = 0.999
    r = run_backtest_weights(cfg, _G["opens"], _G["closes"])
    return {"horizons": hname, "target_vol": vol or 0, "threshold": thr, "decision_h": every, "buffer": buf,
            **summarize(r, _G["split"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--coins", default="BTC")
    p.add_argument("--split", default="2025-01-01")
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg.strategy_type = "ensemble"
    cfg.coins = [x.strip().upper() for x in args.coins.split(",")]
    # Thresholds >= 1/n_coins can never trigger: skip them.
    thresholds = [t for t in THRESHOLD if t < 1 / len(cfg.coins)]
    opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
    combos = list(itertools.product(HORIZONS, TARGET_VOL, thresholds, EVERY_H, BUFFER))
    print(f"{len(combos)} settings to test on {', '.join(cfg.coins)}...")

    rows = []
    with ProcessPoolExecutor(os.cpu_count() or 1, initializer=_init, initargs=(cfg, opens, closes, args.split)) as ex:
        for i, row in enumerate(ex.map(_run, combos), 1):
            rows.append(row)
            print(f"\r{i}/{len(combos)}", end="", flush=True)
    print("\n")
    report(pd.DataFrame(rows), args.split, args.top, ["horizons", "target_vol", "threshold", "decision_h", "buffer"],
           f"sweep_ensemble_{'_'.join(cfg.coins)}.csv")


if __name__ == "__main__":
    main()
