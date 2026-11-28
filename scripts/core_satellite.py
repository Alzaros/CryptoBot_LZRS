"""
"Core + satellite": catch the big rallies with a small, capped share.

- CORE (80-90% of the capital): the current ensemble strategy on the coins of
  config.yaml (BTC, ETH, SOL, XRP). Calm, diversified, follows the trend.
- SATELLITE (10-20%): rotation momentum holding only the single strongest coin
  of a wider 12-coin universe, protected by a trailing stop. This is the part
  that tries to ride a lucky rally (a coin doing +300%) while the most it can
  cost is its own small share.

The two parts are run as separate sub-portfolios (no money moves between
them). Each combination is compared over the full history, over the two
periods (split at 2025-01-01) and with walk-forward validation.

    python -m scripts.core_satellite
    python -m scripts.core_satellite --train 12 --test 3

Needs the data of the 12 coins:
    python -m scripts.download_data --coins BTC,ETH,SOL,XRP,ADA,DOT,LINK,LTC,AVAX,DOGE,ATOM,BCH
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from bot.backtest import run_backtest_weights
from bot.config import load_config
from bot.data import load_prices
from scripts.walk_forward import stats_table, walk_forward

UNIVERSE = "BTC,ETH,SOL,XRP,ADA,DOT,LINK,LTC,AVAX,DOGE,ATOM,BCH"
SAT_SHARE = [0.1, 0.2]
TRAILING = [None, 0.15, 0.25]
LOOKBACK = {"30d": [30], "90d": [90]}

_G = {}


def _init(cfg, opens, closes):
    _G.update(cfg=cfg, opens=opens, closes=closes)


def _satellite(combo):
    lb, ts = combo
    cfg = _G["cfg"].model_copy(deep=True)
    cfg.strategy_type = "rotation"
    r = cfg.rotation
    r.lookback_days, r.top_n, r.trailing_stop = LOOKBACK[lb], 1, ts
    r.trend_days, r.target_vol, r.rebalance_threshold = 100, None, 0.5
    r.decision_every_hours = 168
    cfg.risk.max_drawdown = 0.999
    res = run_backtest_weights(cfg, _G["opens"], _G["closes"])
    return combo, res.equity.resample("1D").last().dropna(), len(res.trades)


def period(curve: pd.Series, split: str, part: int) -> float:
    x = curve.loc[:split] if part == 1 else curve.loc[split:]
    return x.iloc[-1] / x.iloc[0] - 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--universe", default=UNIVERSE)
    p.add_argument("--split", default="2025-01-01")
    p.add_argument("--train", type=int, default=18, help="walk-forward train window (months)")
    p.add_argument("--test", type=int, default=6, help="walk-forward test window (months)")
    args = p.parse_args()

    cfg = load_config(args.config)
    universe = [x.strip().upper() for x in args.universe.split(",")]
    core_coins = list(cfg.coins)
    all_coins = list(dict.fromkeys(core_coins + universe))
    opens, closes = load_prices(all_coins, cfg.timeframe, args.source, args.data_dir)
    print(f"Data: {closes.index[0].date()} -> {closes.index[-1].date()} ({len(all_coins)} coins)")

    # Core: the ensemble exactly as configured (guard off to compare curves).
    core_cfg = cfg.model_copy(deep=True)
    core_cfg.strategy_type = "ensemble"
    core_cfg.risk.max_drawdown = 0.999
    core_res = run_backtest_weights(core_cfg, opens[core_coins], closes[core_coins])
    core = core_res.equity.resample("1D").last().dropna()
    core = core / core.iloc[0]
    btc = next(iter(core_res.benchmarks.values())).resample("1D").last().dropna()
    btc = btc / btc.iloc[0]

    sat_cfg = cfg.model_copy(deep=True)
    sat_cfg.coins = universe
    combos = list(itertools.product(LOOKBACK, TRAILING))
    sats, orders = {}, {}
    with ProcessPoolExecutor(os.cpu_count() or 1, initializer=_init,
                             initargs=(sat_cfg, opens[universe], closes[universe])) as ex:
        for combo, curve, n in ex.map(_satellite, combos):
            sats[combo] = curve / curve.iloc[0]
            orders[combo] = n

    curves = {"Core only (100% ensemble)": core}
    for share, (lb, ts) in itertools.product(SAT_SHARE, combos):
        name = f"{1 - share:.0%} core + {share:.0%} sat {lb} stop={'none' if ts is None else f'{ts:.0%}'}"
        curves[name] = (1 - share) * core + share * sats[(lb, ts)].reindex(core.index, method="ffill")
    for lb, ts in combos:
        curves[f"Satellite alone {lb} stop={'none' if ts is None else f'{ts:.0%}'}"] = sats[(lb, ts)]
    curves["Hold BTC"] = btc

    print("\n=== Full period ===")
    table = stats_table(curves)
    table["P1 vs BTC"] = [f"{period(c, args.split, 1) - period(btc, args.split, 1):+.0%}" for c in curves.values()]
    table["P2 vs BTC"] = [f"{period(c, args.split, 2) - period(btc, args.split, 2):+.0%}" for c in curves.values()]
    print(table.to_string())
    print("\nSatellite orders:", ", ".join(f"{lb}/{ts or 'none'}: {n}" for (lb, ts), n in orders.items()))

    # Walk-forward: among core-only and the core+satellite mixes, pick the best
    # on each train window and keep only its unseen test result.
    candidates = {k: v for k, v in curves.items() if "core" in k.lower()}
    oos, choices = walk_forward(candidates, args.train, args.test)
    print(f"\n=== Walk-forward (train {args.train} months / test {args.test} months) ===")
    show = choices.copy()
    show[show.columns[3]] = show[show.columns[3]].map(lambda x: f"{x:.2f}")
    show["test_return"] = show["test_return"].map(lambda x: f"{x:+.0%}")
    print(show.to_string(index=False))
    idx = oos.index
    best_full = max((k for k in candidates if k != "Core only (100% ensemble)"),
                    key=lambda k: curves[k].iloc[-1])
    print(f"\nOut-of-sample {idx[0].date()} -> {idx[-1].date()}:")
    print(stats_table({
        "Walk-forward pick": oos / oos.iloc[0],
        "Core only": core.reindex(idx, method="ffill") / core.reindex(idx, method="ffill").iloc[0],
        f"Best mix in hindsight ({best_full})": curves[best_full].reindex(idx, method="ffill")
        / curves[best_full].reindex(idx, method="ffill").iloc[0],
        "Hold BTC": btc.reindex(idx, method="ffill") / btc.reindex(idx, method="ffill").iloc[0],
    }).to_string())
    print("\nWhat to look at: does a mix beat 'Core only' on Calmar/Sortino in BOTH periods,"
          "\nwith a max drawdown that stays close to the core's? If not, the satellite is not worth it.")


if __name__ == "__main__":
    main()
