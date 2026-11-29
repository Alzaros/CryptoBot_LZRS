"""
Run a backtest with the settings of config.yaml (overridable from the CLI).

Examples:
    python -m scripts.run_backtest
    python -m scripts.run_backtest --no-guard --yearly       # judge the strategy alone, year by year
    python -m scripts.run_backtest --start 2025-01-01 --trades
    python -m scripts.run_backtest --strategy rotation --coins BTC,ETH,SOL,XRP,ADA,LINK --top 3
    python -m scripts.run_backtest --demo                    # made-up prices, to check the install
"""

import argparse

from bot.backtest import backtest
from bot.config import load_config
from bot.data import load_prices


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="binance")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--start", help="only keep data from this date")
    p.add_argument("--end", help="only keep data up to this date")
    p.add_argument("--trades", action="store_true", help="print every order")
    p.add_argument("--yearly", action="store_true", help="print year-by-year returns")
    p.add_argument("--demo", action="store_true", help="use synthetic prices")
    # Common overrides
    p.add_argument("--strategy", choices=["jump", "ensemble", "rotation"], help="strategy type")
    p.add_argument("--coins", help="basket, e.g. BTC,ETH,SOL")
    p.add_argument("--no-guard", action="store_true", help="disable the max drawdown guard")
    p.add_argument("--emergency", type=float, help="per-coin emergency exit, e.g. 0.2 = -20%% in 24 h (0 = off)")
    p.add_argument("--no-fees", action="store_true", help="zero fees and slippage (to see the raw result)")
    p.add_argument("--every", type=float, help="decision frequency in hours (e.g. 24)")
    p.add_argument("--vol", type=float, help="ensemble/rotation: target volatility, e.g. 0.5 (0 = none)")
    # "jump" strategy
    p.add_argument("--no-safe", action="store_true", help="jump: disable the safe mode")
    p.add_argument("--mode", choices=["reversion", "momentum"], help="jump: how to pick coins")
    p.add_argument("--margin", type=float, help="jump: jump_margin (e.g. 0.05)")
    p.add_argument("--ema", type=float, help="jump: ratio_ema_hours (e.g. 168)")
    p.add_argument("--hold", type=float, help="jump: min_hold_hours (e.g. 72)")
    p.add_argument("--safe-ema", type=float, help="jump: market_ema_hours (e.g. 1200 = 50 days)")
    p.add_argument("--scope", choices=["basket", "coin"], help="jump: safe mode per basket or per coin")
    p.add_argument("--exit", type=float, help="jump: safe_exit_below (e.g. 0.03)")
    p.add_argument("--reenter", type=float, help="jump: safe_reenter_above (e.g. -0.02 = 2%% above the trend)")
    p.add_argument("--direct", help="jump: direct pairs, e.g. BTC (SOL/BTC, XRP/BTC...); 'none' for none")
    # "ensemble" strategy
    p.add_argument("--horizons", help="ensemble: lengths in days, e.g. 20,50,100,200")
    p.add_argument("--thr", type=float, help="ensemble/rotation: rebalance threshold, e.g. 0.2")
    p.add_argument("--buffer", type=float, help="ensemble: margin above the average, e.g. 0.02")
    p.add_argument("--btc-filter", action="store_true", help="ensemble: altcoins only when BTC's trend is up")
    # "rotation" strategy
    p.add_argument("--top", type=int, help="rotation: number of coins held")
    p.add_argument("--lookbacks", help="rotation: momentum lengths in days, e.g. 30,90")
    p.add_argument("--trend", type=float, help="rotation: trend filter in days (0 = none)")
    p.add_argument("--trailing", type=float, help="rotation: trailing stop, e.g. 0.2 = -20%% from peak (0 = none)")
    args = p.parse_args()

    cfg = load_config(args.config)
    s, e, r = cfg.strategy, cfg.ensemble, cfg.rotation
    if args.strategy:
        cfg.strategy_type = args.strategy
    if args.coins:
        cfg.coins = [c.strip().upper() for c in args.coins.split(",")]
    if args.no_guard:
        cfg.risk.max_drawdown = 0.999
    if args.no_fees:
        cfg.costs.fee_rate = cfg.costs.slippage = 0.0
    if args.every is not None:
        s.decision_every_hours = e.decision_every_hours = r.decision_every_hours = args.every
    if args.vol is not None:
        e.target_vol = r.target_vol = args.vol or None
    if args.no_safe:
        s.safe_mode = False
    if args.mode:
        s.mode = args.mode
    if args.margin is not None:
        s.jump_margin = args.margin
    if args.ema is not None:
        s.ratio_ema_hours = args.ema
    if args.hold is not None:
        s.min_hold_hours = args.hold
    if args.safe_ema is not None:
        s.market_ema_hours = args.safe_ema
    if args.scope:
        s.safe_scope = args.scope
    if args.exit is not None:
        s.safe_exit_below = args.exit
    if args.reenter is not None:
        s.safe_reenter_above = args.reenter
    if args.direct:
        cfg.costs.direct_pairs = [] if args.direct == "none" else [c.strip().upper() for c in args.direct.split(",")]
    if args.horizons:
        e.horizons_days = [float(x) for x in args.horizons.split(",")]
    if args.thr is not None:
        e.rebalance_threshold = r.rebalance_threshold = args.thr
    if args.buffer is not None:
        e.buffer = args.buffer
    if args.btc_filter:
        e.btc_filter = True
    if args.emergency is not None:
        cfg.risk.emergency_drop = args.emergency or None
    if args.top is not None:
        r.top_n = args.top
    if args.lookbacks:
        r.lookback_days = [float(x) for x in args.lookbacks.split(",")]
    if args.trend is not None:
        r.trend_days = args.trend or None
    if args.trailing is not None:
        r.trailing_stop = args.trailing or None

    if args.demo:
        from bot.synthetic import synthetic_prices

        opens, closes = synthetic_prices(cfg.coins, days=365, bar_hours=cfg.bar_hours)
        print("⚠️  SYNTHETIC data: this result says nothing about the real market.\n")
    else:
        opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
        opens, closes = opens.loc[args.start : args.end], closes.loc[args.start : args.end]

    result = backtest(cfg, opens, closes)
    print(result.summary())
    if args.yearly:
        print("\nYear by year:")
        print(result.yearly().map(lambda x: f"{x:+.1%}").to_string())
    if args.trades:
        print("\nOrders:")
        for t in result.trades:
            print(f"  {t.time:%Y-%m-%d %H:%M}  {t.side:<4} {t.coin:<7} @ {t.price:<12.6g} {t.value_eur:>9.2f}  {t.reason}")


if __name__ == "__main__":
    main()
