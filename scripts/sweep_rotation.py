"""
ROBUST settings search for the "rotation" momentum strategy, with an
analysis of WHAT actually matters, and a comparison with the ensemble
strategy currently in config.yaml.

    # 1. Download the wider basket (once)
    python -m scripts.download_data --start 2022-01-01 --coins BTC,ETH,SOL,XRP,ADA,DOT,LINK,LTC,AVAX,DOGE,ATOM,BCH
    # 2. Run the search
    python -m scripts.sweep_rotation
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from bot.backtest import run_backtest_weights
from bot.config import load_config
from bot.data import load_prices
from scripts.sweep_common import period_return, report, summarize

UNIVERSE = "BTC,ETH,SOL,XRP,ADA,DOT,LINK,LTC,AVAX,DOGE,ATOM,BCH"
LOOKBACKS = {"30d": [30], "90d": [90], "30+90d": [30, 90], "14+30+90d": [14, 30, 90]}
TOP_N = [2, 3, 4]
TREND_DAYS = [None, 50, 100, 200]
EVERY_H = [24, 168]
TARGET_VOL = [None, 0.5]

_G = {}


def _init(cfg, opens, closes, split):
    _G.update(cfg=cfg, opens=opens, closes=closes, split=split)


def _run(combo):
    lb, top, trend, every, vol = combo
    cfg = _G["cfg"].model_copy(deep=True)
    r = cfg.rotation
    r.lookback_days, r.top_n, r.trend_days = LOOKBACKS[lb], top, trend
    r.decision_every_hours, r.target_vol = every, vol
    r.rebalance_threshold = min(0.1, 0.5 / top)
    cfg.risk.max_drawdown = 0.999
    res = run_backtest_weights(cfg, _G["opens"], _G["closes"])
    return {"momentum": lb, "top_n": top, "trend_days": trend or 0, "decision_h": every, "target_vol": vol or 0,
            **summarize(res, _G["split"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--coins", default=UNIVERSE)
    p.add_argument("--split", default="2025-01-01")
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args()

    base = load_config(args.config)
    cfg = base.model_copy(deep=True)
    cfg.strategy_type = "rotation"
    cfg.coins = [x.strip().upper() for x in args.coins.split(",")]
    opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
    combos = list(itertools.product(LOOKBACKS, TOP_N, TREND_DAYS, EVERY_H, TARGET_VOL))
    print(f"{len(combos)} settings to test on {len(cfg.coins)} coins "
          f"({closes.index[0]:%Y-%m-%d} -> {closes.index[-1]:%Y-%m-%d})...")

    rows = []
    with ProcessPoolExecutor(os.cpu_count() or 1, initializer=_init, initargs=(cfg, opens, closes, args.split)) as ex:
        for i, row in enumerate(ex.map(_run, combos), 1):
            rows.append(row)
            print(f"\r{i}/{len(combos)}", end="", flush=True)
    print("\n")
    report(pd.DataFrame(rows), args.split, args.top, ["momentum", "top_n", "trend_days", "decision_h", "target_vol"],
           "sweep_rotation_results.csv")

    # References over the same period, including the strategy in config.yaml.
    print("\n=== REFERENCES OVER THE SAME PERIOD ===")
    start, end = closes.index[0], closes.index[-1]
    if base.strategy_type in ("ensemble", "rotation"):
        ref = base.model_copy(deep=True)
        ref.risk.max_drawdown = 0.999
        o2, c2 = load_prices(ref.coins, ref.timeframe, args.source, args.data_dir)
        s = summarize(run_backtest_weights(ref, o2.loc[start:end], c2.loc[start:end]), args.split)
        print(f"  config.yaml ({base.strategy_type}, {','.join(ref.coins)})  return {s['return']:+.0%}  "
              f"max DD {s['max_drawdown']:+.0%}  period 1 {s['period_1']:+.0%}  period 2 {s['period_2']:+.0%}  "
              f"orders {s['orders']}")
    any_run = run_backtest_weights(cfg, opens, closes)
    for name, curve in any_run.benchmarks.items():
        print(f"  {name:<12} return {curve.iloc[-1] / curve.iloc[0] - 1:+.0%}  "
              f"max DD {(curve / curve.cummax() - 1).min():+.0%}  "
              f"period 1 {period_return(curve, args.split, 1):+.0%}  period 2 {period_return(curve, args.split, 2):+.0%}")


if __name__ == "__main__":
    main()
