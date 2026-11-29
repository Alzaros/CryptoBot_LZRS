"""
Test the per-coin emergency exit against the current config.

Runs the strategy of config.yaml with and without the emergency exit, for
several drop limits and cooldowns. The emergency exit is insurance: it is
worth it if it costs little in normal times (return, number of orders) and
cuts the worst falls.

    python -m scripts.sweep_emergency
    python -m scripts.sweep_emergency --coins BTC,ETH,SOL,XRP,ADA,DOGE
"""

import argparse
import itertools

import pandas as pd

from bot.backtest import backtest, curve_stats
from bot.config import load_config
from bot.data import load_prices
from scripts.sweep_common import period_return

DROPS = [None, 0.15, 0.20, 0.25, 0.30]
WINDOWS_H = [24]
COOLDOWNS_H = [24, 72, 168]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--coins", help="override the basket of config.yaml")
    p.add_argument("--split", default="2025-01-01")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.coins:
        cfg.coins = [x.strip().upper() for x in args.coins.split(",")]
    opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
    print(f"{cfg.strategy_type} on {', '.join(cfg.coins)}, {closes.index[0].date()} -> {closes.index[-1].date()}\n")

    rows = []
    combos = [(None, 24, 0)] + [c for c in itertools.product(DROPS, WINDOWS_H, COOLDOWNS_H) if c[0]]
    for drop, window, cooldown in combos:
        c = cfg.model_copy(deep=True)
        c.risk.emergency_drop, c.risk.emergency_window_hours, c.risk.emergency_cooldown_hours = drop, window, cooldown
        r = backtest(c, opens, closes)
        st = curve_stats(r.equity)
        btc = next(iter(r.benchmarks.values()))
        p1, p2 = (period_return(r.equity, args.split, k) for k in (1, 2))
        rows.append({
            "emergency": "off" if drop is None else f"-{drop:.0%}/{window:.0f}h, block {cooldown:.0f}h",
            "Return": f"{st['return']:+.0%}", "Max DD": f"{st['max_drawdown']:+.0%}",
            "Sortino": f"{st['sortino']:.2f}", "Calmar": f"{st['calmar']:.2f}",
            "P1 vs BTC": f"{p1 - period_return(btc, args.split, 1):+.0%}",
            "P2 vs BTC": f"{p2 - period_return(btc, args.split, 2):+.0%}",
            "orders": len(r.trades), "exits": r.emergency_exits,
            "guard": r.halted_at.date() if r.halted_at is not None else "-",
        })
        print(f"\r{len(rows)}/{len(combos)}", end="", flush=True)
    print("\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nexits = number of emergency sells; guard = date the -30% drawdown guard fired, if it did."
          "\nA good setting keeps Return and Calmar close to 'off' (or better) with few exits.")


if __name__ == "__main__":
    main()
