"""Tuning crypto/crypto routing with the real Kraken pairs.

Cash in USDC (like the bot), EUR/USD neutralised (USDC = 1 EUR) so that a
setting is not confused with dollar luck, 30% flat tax. Net result (all sold
to EUR at the end), two baskets: BTC/ETH/XRP/TRX and BTC/ETH/XRP, from
2021-01-01 by default.

What varies:
  swaps       direct swaps between coins, or everything through USDC
  hubs        intermediaries: BTC + USDC, or ETH as well
  slip        slippage on crypto/crypto pairs (0.1 / 0.2 / 0.4%)
  threshold   rebalance threshold = factor / number of coins

    python -m research.crypto_crypto_tune <coinmetrics csv dir> <exchange-rates daily.csv> [start]
"""
import itertools
import sys
from pathlib import Path

import pandas as pd

from bot.config import load_config
from research.crypto_crypto import load, simulate


def main():
    src, fx = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = load_config("config.yaml")
    cfg.strategy_type = "ensemble"
    start = sys.argv[3] if len(sys.argv) > 3 else "2021-01-01"
    data = {}
    for coins in (["BTC", "ETH", "XRP", "TRX"], ["BTC", "ETH", "XRP"]):
        px = load(src, fx, coins)
        px["USDC"] = 1.0
        data[len(coins)] = (coins, px)
    rows = []
    grid = itertools.product([True, False], [("BTC", "USDC"), ("BTC", "ETH", "USDC")],
                             [0.001, 0.002, 0.004], [0.6, 0.8, 0.95])
    for swaps, hubs, slip, thr in grid:
        if not swaps and hubs != ("BTC", "USDC"):
            continue  # hubs only matter for swaps (TRX -> USDC always goes through BTC)
        c = cfg.model_copy(deep=True)
        c.costs.direct_slippage = slip
        row = dict(swaps=swaps, hubs="/".join(hubs), slip=slip, threshold=thr)
        for coins, px in data.values():
            r = simulate(c, px, coins, "USDC", list(hubs), swaps, start, thr_factor=thr)
            tag = f"{len(coins)}c"
            row |= {f"net_{tag}": r["net"], f"dd_{tag}": r["max_dd"], f"ord_{tag}": r["orders_yr"]}
        rows.append(row)
    df = pd.DataFrame(rows)
    df["worst_net"] = df[["net_4c", "net_3c"]].min(axis=1)
    df = df.sort_values("worst_net", ascending=False)
    pd.set_option("display.width", 200)
    pct = {k: "{:+.0%}".format for k in df.columns if k.startswith(("net", "dd", "worst"))}
    print(df.to_string(index=False, formatters=pct | {"slip": "{:.1%}".format}))
    df.to_csv("research/crypto_crypto_tune.csv", index=False)


if __name__ == "__main__":
    main()
