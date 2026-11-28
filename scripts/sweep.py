"""
Compare plusieurs réglages d'un coup (garde-fou désactivé pour juger la
stratégie elle-même). Affiche un tableau trié du meilleur au pire.

    python -m scripts.sweep
    python -m scripts.sweep --start 2024-01-01

Attention au piège : le meilleur réglage sur le passé n'est pas forcément
bon pour l'avenir. Un réglage fiable est bon sur PLUSIEURS périodes, pas
seulement sur l'ensemble. Vérifie-le ensuite avec run_backtest --yearly.
"""

import argparse
import itertools

import pandas as pd

from bot.backtest import run_backtest
from bot.config import load_config
from bot.data import load_prices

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
        years = r.yearly()["Stratégie"]
        rows.append({
            "mode": mode, "ema_h": ema, "marge": margin, "refuge": "oui" if safe else "non",
            "rendement": st["rendement"], "par_an": st["par_an"], "pire_baisse": st["pire_baisse"],
            "pire_annee": years.min(), "ordres": st["ordres"], "temps_eur": st["temps_eur"],
        })
        print(f"\r{i}/{len(combos)} réglages testés", end="", flush=True)
    print("\n")

    df = pd.DataFrame(rows).sort_values("par_an", ascending=False)
    pct = ["rendement", "par_an", "pire_baisse", "pire_annee", "temps_eur"]
    out = df.copy()
    for col in pct:
        out[col] = out[col].map(lambda x: f"{x:+.1%}" if col != "temps_eur" else f"{x:.0%}")
    print(out.to_string(index=False))

    print("\nRéférences sur la même période :")
    for name, curve in r.benchmarks.items():
        st = r._stats(curve)
        print(f"  {name:<18} rendement {st['rendement']:+.1%}  par an {st['par_an']:+.1%}  pire baisse {st['pire_baisse']:+.1%}")


if __name__ == "__main__":
    main()
