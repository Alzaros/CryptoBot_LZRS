"""
Lance un backtest de la stratégie avec les réglages de config.yaml.

Exemples :
    python -m scripts.run_backtest
    python -m scripts.run_backtest --no-guard --yearly       # juger la stratégie seule, année par année
    python -m scripts.run_backtest --mode momentum --margin 0.05 --ema 168
    python -m scripts.run_backtest --start 2024-01-01 --trades
    python -m scripts.run_backtest --demo                    # données inventées, pour tester l'installation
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
    p.add_argument("--start", help="ne garder que les données à partir de cette date")
    p.add_argument("--end", help="ne garder que les données jusqu'à cette date")
    p.add_argument("--trades", action="store_true", help="afficher la liste des ordres")
    p.add_argument("--yearly", action="store_true", help="afficher le rendement année par année")
    p.add_argument("--demo", action="store_true", help="utiliser des prix synthétiques")
    # Surcharges rapides de config.yaml (pratique pour comparer)
    p.add_argument("--no-guard", action="store_true", help="désactiver le garde-fou de perte max")
    p.add_argument("--no-safe", action="store_true", help="désactiver le mode refuge")
    p.add_argument("--mode", choices=["reversion", "momentum"])
    p.add_argument("--margin", type=float, help="jump_margin (ex. 0.05)")
    p.add_argument("--ema", type=float, help="ratio_ema_hours (ex. 168)")
    p.add_argument("--hold", type=float, help="min_hold_hours (ex. 72)")
    p.add_argument("--safe-ema", type=float, help="market_ema_hours (ex. 1200 = 50 jours)")
    p.add_argument("--scope", choices=["basket", "coin"], help="safe_scope : refuge global ou par crypto")
    p.add_argument("--direct", help="paires directes, ex. BTC (SOL/BTC, XRP/BTC...) ; 'none' pour aucune")
    p.add_argument("--every", type=float, help="decision_every_hours (ex. 24 = une décision par jour)")
    p.add_argument("--exit", type=float, help="safe_exit_below (ex. 0.03)")
    p.add_argument("--reenter", type=float, help="safe_reenter_above (ex. -0.01 = revenir 1 %% au-dessus de la tendance)")
    # Stratégie "ensemble"
    p.add_argument("--strategy", choices=["jump", "ensemble"], help="type de stratégie")
    p.add_argument("--horizons", help="ensemble : durées en jours, ex. 10,20,50,100")
    p.add_argument("--vol", type=float, help="ensemble : volatilité cible, ex. 0.6 (0 = aucune)")
    p.add_argument("--thr", type=float, help="ensemble : seuil de rééquilibrage, ex. 0.15")
    p.add_argument("--buffer", type=float, help="ensemble : marge au-dessus de la moyenne, ex. 0.02")
    p.add_argument("--no-fees", action="store_true", help="frais et glissement à 0 (pour voir le résultat brut)")
    p.add_argument("--coins", help="panier, ex. BTC,ETH,SOL")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.no_guard:
        cfg.risk.max_drawdown = 0.999
    if args.no_safe:
        cfg.strategy.safe_mode = False
    if args.mode:
        cfg.strategy.mode = args.mode
    if args.margin is not None:
        cfg.strategy.jump_margin = args.margin
    if args.ema is not None:
        cfg.strategy.ratio_ema_hours = args.ema
    if args.hold is not None:
        cfg.strategy.min_hold_hours = args.hold
    if args.safe_ema is not None:
        cfg.strategy.market_ema_hours = args.safe_ema
    if args.scope:
        cfg.strategy.safe_scope = args.scope
    if args.direct:
        cfg.costs.direct_pairs = [] if args.direct == "none" else [c.strip().upper() for c in args.direct.split(",")]
    if args.every is not None:
        cfg.strategy.decision_every_hours = args.every
    if args.exit is not None:
        cfg.strategy.safe_exit_below = args.exit
    if args.reenter is not None:
        cfg.strategy.safe_reenter_above = args.reenter
    if args.strategy:
        cfg.strategy_type = args.strategy
    if args.horizons:
        cfg.ensemble.horizons_days = [float(x) for x in args.horizons.split(",")]
    if args.vol is not None:
        cfg.ensemble.target_vol = args.vol or None
    if args.thr is not None:
        cfg.ensemble.rebalance_threshold = args.thr
    if args.buffer is not None:
        cfg.ensemble.buffer = args.buffer
    if args.every is not None:
        cfg.ensemble.decision_every_hours = args.every
    if args.no_fees:
        cfg.costs.fee_rate = cfg.costs.slippage = 0.0
    if args.coins:
        cfg.coins = [c.strip().upper() for c in args.coins.split(",")]

    if args.demo:
        from bot.synthetic import synthetic_prices

        opens, closes = synthetic_prices(cfg.coins, days=365, bar_hours=cfg.bar_hours)
        print("⚠️  Données SYNTHÉTIQUES : ce résultat ne dit rien du vrai marché.\n")
    else:
        opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
        opens, closes = opens.loc[args.start : args.end], closes.loc[args.start : args.end]

    result = backtest(cfg, opens, closes)
    print(result.summary())
    if args.yearly:
        print("\nAnnée par année :")
        print(result.yearly().map(lambda x: f"{x:+.1%}").to_string())
    if args.trades:
        print("\nOrdres :")
        for t in result.trades:
            print(f"  {t.time:%Y-%m-%d %H:%M}  {t.side:<4} {t.coin:<5} @ {t.price:<12.6g} {t.value_eur:>9.2f}  {t.reason}")


if __name__ == "__main__":
    main()
