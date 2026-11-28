"""
Lance un backtest de la stratégie avec les réglages de config.yaml.

Exemples :
    python -m scripts.run_backtest
    python -m scripts.run_backtest --start 2024-01-01 --trades
    python -m scripts.run_backtest --demo     # données inventées, pour tester l'installation
"""

import argparse

from bot.backtest import run_backtest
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
    p.add_argument("--demo", action="store_true", help="utiliser des prix synthétiques")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.demo:
        from bot.synthetic import synthetic_prices

        opens, closes = synthetic_prices(cfg.coins, days=365, bar_hours=cfg.bar_hours)
        print("⚠️  Données SYNTHÉTIQUES : ce résultat ne dit rien du vrai marché.\n")
    else:
        opens, closes = load_prices(cfg.coins, cfg.timeframe, args.source, args.data_dir)
        opens, closes = opens.loc[args.start : args.end], closes.loc[args.start : args.end]

    result = run_backtest(cfg, opens, closes)
    print(result.summary())
    if args.trades:
        print("\nOrdres :")
        for t in result.trades:
            print(f"  {t.time:%Y-%m-%d %H:%M}  {t.side:<4} {t.coin:<5} @ {t.price:<12.6g} {t.value_eur:>9.2f}  {t.reason}")


if __name__ == "__main__":
    main()
