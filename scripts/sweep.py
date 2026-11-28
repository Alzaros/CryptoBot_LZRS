"""
Compare many settings of the "jump" strategy at once (drawdown guard off,
to judge the strategy itself).

    python -m scripts.sweep
    python -m scripts.sweep --start 2024-01-01

Beware: the best setting on past data is not necessarily good in the future.
A reliable setting is good over SEVERAL periods, not just overall.
"""

import argparse
import itertools

import pandas as pd

from bot.backtest import run_backtest
from bot.config import load_config
from bot.data import load_prices
from scripts.sweep_common import fmt

MODES = ["reversion", "momentum"]
EMA_HOURS = [24, 72, 168, 336]
MARGINS = [0.02, 0.04, 0.08]
SAFE = [True, False]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--start")
    p.add_argument("--end")
    args = p.parse_args()

    base = load_config(args.config)
    base.strategy_type = "jump"
    opens, closes = load_prices(base.coins, base.timeframe, args.source, args.data_dir)
    opens, closes = opens.loc[args.start : args.end], closes.loc[args.start : args.end]

    rows = []
    combos = list(itertools.product(MODES, EMA_HOURS, MARGINS, SAFE))
    for i, (mode, ema, margin, safe) in enumerate(combos, 1):
        cfg = base.model_copy(deep=True)
        cfg.risk.max_drawdown = 0.999
        cfg.strategy.mode, cfg.strategy.ratio_ema_hours = mode, ema
        cfg.strategy.jump_margin, cfg.strategy.safe_mode = margin, safe
        r = run_backtest(cfg, opens, closes)
        st = r.stats()
        rows.append({"mode": mode, "ema_h": ema, "margin": margin, "safe": safe, **st,
                     "worst_year": r.yearly()["Strategy"].min()})
        print(f"\r{i}/{len(combos)} settings tested", end="", flush=True)
    print("\n")

    df = pd.DataFrame(rows).sort_values("cagr", ascending=False)
    out = fmt(df)
    out["worst_year"] = df["worst_year"].map(lambda x: f"{x:+.1%}")
    print(out.to_string(index=False))
    print("\nReferences over the same period:")
    for name, curve in r.benchmarks.items():
        st = r._stats(curve)
        print(f"  {name:<14} return {st['return']:+.1%}  per year {st['cagr']:+.1%}  max DD {st['max_drawdown']:+.1%}")


if __name__ == "__main__":
    main()
