"""
Walk-forward validation: would the settings search have worked IN REAL TIME?

A normal sweep picks the best settings by looking at the whole history, which
is cheating a little: we already know what happened. Walk-forward removes that:

1. Every settings combination is backtested once over the full history.
2. The history is cut into rolling windows: train on N months, then test on
   the next M months.
3. For each window, the combination with the best Calmar ratio (return per
   unit of drawdown) on the TRAIN months is picked, and only its result on the
   TEST months (never seen during the choice) is kept.
4. The test slices are chained into one "out-of-sample" curve, compared with
   the fixed settings of config.yaml and with holding BTC over the same time.

If the out-of-sample curve stays good, the method is robust. If it collapses,
the sweep results were mostly luck.

Note: switching settings at a window boundary is assumed free (no extra
orders), which slightly flatters the walk-forward curve.

    python -m scripts.walk_forward --coins BTC,ETH,SOL,XRP
    python -m scripts.walk_forward --coins BTC,ETH,SOL,XRP --train 12 --test 3
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from bot.backtest import curve_stats, run_backtest_weights
from bot.config import load_config
from bot.data import load_prices

HORIZONS = {"short": [5, 10, 20, 50], "medium": [10, 20, 50, 100], "long": [20, 50, 100, 200]}
TARGET_VOL = [None, 0.5, 0.8]
THRESHOLD = [0.1, 0.2]
EVERY_H = [24]
BUFFER = [0.0, 0.02]

_G = {}


def _init(cfg, opens, closes):
    _G.update(cfg=cfg, opens=opens, closes=closes)


def _run(combo):
    hname, vol, thr, every, buf = combo
    cfg = _G["cfg"].model_copy(deep=True)
    e = cfg.ensemble
    e.horizons_days, e.target_vol, e.rebalance_threshold = HORIZONS[hname], vol, thr
    e.decision_every_hours, e.buffer = every, buf
    cfg.risk.max_drawdown = 0.999
    r = run_backtest_weights(cfg, _G["opens"], _G["closes"])
    name = f"{hname}/vol={vol or 0}/thr={thr}/{every}h/buf={buf}"
    return name, r.equity.resample("1D").last().dropna()


def windows(index: pd.DatetimeIndex, train_months: int, test_months: int):
    """Yield (train_start, train_end, test_end) for rolling windows."""
    start = index[0]
    while True:
        train_end = start + pd.DateOffset(months=train_months)
        test_end = train_end + pd.DateOffset(months=test_months)
        if train_end >= index[-1]:
            return
        yield start, train_end, min(test_end, index[-1])
        start += pd.DateOffset(months=test_months)


def walk_forward(curves: dict[str, pd.Series], train_months: int, test_months: int,
                 score: str = "calmar") -> tuple[pd.Series, pd.DataFrame]:
    """Chain the test slices of the combination that scored best on each
    train window. Returns (out-of-sample curve starting at 1.0, choices)."""
    df = pd.DataFrame(curves).dropna()
    # Skip the warmup, where every strategy is still flat in EUR.
    moving = (df.diff().abs() > 1e-12).any(axis=1)
    if moving.any():
        df = df.loc[moving.idxmax() - pd.Timedelta(days=1):]
    level, rows, parts = 1.0, [], []
    for t0, t1, t2 in windows(df.index, train_months, test_months):
        train = df.loc[t0:t1]
        scores = {k: curve_stats(train[k])[score] for k in df.columns}
        best = max(scores, key=scores.get)
        test = df.loc[t1:t2, best]
        if len(test) < 2:
            continue
        seg = test / test.iloc[0] * level
        parts.append(seg if not parts else seg.iloc[1:])
        level = seg.iloc[-1]
        rows.append({"test_from": t1.date(), "test_to": t2.date(), "picked": best,
                     f"train_{score}": scores[best], "test_return": test.iloc[-1] / test.iloc[0] - 1})
    return pd.concat(parts), pd.DataFrame(rows)


def rebase(curve: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    x = curve.reindex(index, method="ffill")
    return x / x.iloc[0]


def stats_table(curves: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, c in curves.items():
        s = curve_stats(c)
        rows.append({"": name, "Return": f"{s['return']:+.0%}", "Per yr": f"{s['cagr']:+.0%}",
                     "Max DD": f"{s['max_drawdown']:+.0%}", "DD days": f"{s['dd_days']:.0f}",
                     "Sharpe": f"{s['sharpe']:.2f}", "Sortino": f"{s['sortino']:.2f}",
                     "Calmar": f"{s['calmar']:.2f}", "Win mo": f"{s['win_months']:.0%}"})
    return pd.DataFrame(rows).set_index("")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--coins", default="BTC,ETH,SOL,XRP")
    p.add_argument("--train", type=int, default=18, help="train window (months)")
    p.add_argument("--test", type=int, default=6, help="test window (months)")
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg.strategy_type = "ensemble"
    cfg.coins = [x.strip().upper() for x in args.coins.split(",")]
    thresholds = [t for t in THRESHOLD if t < 1 / len(cfg.coins)]
    opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
    combos = list(itertools.product(HORIZONS, TARGET_VOL, thresholds, EVERY_H, BUFFER))
    print(f"{len(combos)} settings on {', '.join(cfg.coins)}, train {args.train} months / test {args.test} months...")

    curves = {}
    with ProcessPoolExecutor(os.cpu_count() or 1, initializer=_init, initargs=(cfg, opens, closes)) as ex:
        for i, (name, curve) in enumerate(ex.map(_run, combos), 1):
            curves[name] = curve
            print(f"\r{i}/{len(combos)}", end="", flush=True)
    print("\n")

    oos, choices = walk_forward(curves, args.train, args.test)

    fixed_cfg = cfg.model_copy(deep=True)
    fixed_cfg.risk.max_drawdown = 0.999
    fixed = run_backtest_weights(fixed_cfg, opens, closes)
    btc = next(iter(fixed.benchmarks.values()))

    print("=== Settings picked on each train window ===")
    show = choices.copy()
    show[show.columns[3]] = show[show.columns[3]].map(lambda x: f"{x:.2f}")
    show["test_return"] = show["test_return"].map(lambda x: f"{x:+.0%}")
    print(show.to_string(index=False))

    idx = oos.index
    print(f"\n=== Out-of-sample comparison ({idx[0].date()} -> {idx[-1].date()}) ===")
    print(stats_table({
        "Walk-forward": oos / oos.iloc[0],
        "Fixed config.yaml": rebase(fixed.equity.resample("1D").last(), idx),
        "Hold BTC": rebase(btc.resample("1D").last(), idx),
    }).to_string())
    print("\nWalk-forward close to the fixed settings = the settings were not just lucky.")


if __name__ == "__main__":
    main()
