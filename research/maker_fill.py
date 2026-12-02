"""Maker limit orders: what share would be filled, and at what price?

Replays, on Bitstamp 1-minute history (BTC/USD, 2022 -> 2026), one order
posted every day at 00:00 UTC (the bot's decision time), on the buy and sell
side. The order is posted at the last price (approximation of the best
bid / ask: the BTC spread is tiny). It counts as filled only if the price goes
STRICTLY beyond it (cautious: we don't know our place in the queue). Option:
re-post the order at the new price every `repeg` minutes. After `wait`
minutes, the rest goes to market (taker fee).

Effective cost = fee + gap between the price obtained and the price at decision time.
"""
import sys
import numpy as np
import pandas as pd

MAKER, TAKER, SLIP = 0.004, 0.008, 0.0005

def main(path):
    df = pd.read_csv(path)
    df = df[df.timestamp >= pd.Timestamp("2022-01-01", tz="UTC").timestamp()].reset_index(drop=True)
    ts, lo, hi, cl = df.timestamp.to_numpy(), df.low.to_numpy(), df.high.to_numpy(), df.close.to_numpy()
    starts = np.flatnonzero(ts % 86400 == 0)
    rows = []
    for wait, repeg in [(2, 0), (10, 0), (10, 2), (15, 3), (30, 0), (30, 5), (120, 0), (120, 10)]:
        for side in ("buy", "sell"):
            costs, fills = [], 0
            for s in starts:
                if s == 0 or s + wait >= len(cl):
                    continue
                ref = cl[s - 1]              # price when the decision is made
                px = ref
                done = None
                for k in range(wait):
                    i = s + k
                    if repeg and k and k % repeg == 0:
                        px = cl[i - 1]       # re-post at the latest price
                    if (side == "buy" and lo[i] < px) or (side == "sell" and hi[i] > px):
                        done = px
                        break
                if done is not None:
                    fills += 1
                    move = (done / ref - 1) if side == "buy" else (ref / done - 1)
                    costs.append(MAKER + move)
                else:
                    mk = cl[s + wait - 1]
                    move = (mk / ref - 1) if side == "buy" else (ref / mk - 1)
                    costs.append(TAKER + SLIP + move)
            c = np.array(costs)
            rows.append(dict(wait_min=wait, repost_min=repeg, side=side, maker_share=fills / len(c),
                             mean_cost=c.mean(), median_cost=np.median(c)))
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    g = out.groupby(["wait_min", "repost_min"])[["maker_share", "mean_cost"]].mean().round(4)
    print("\nAverage of buy + sell:\n", g.to_string())
    print(f"\nReference: plain market order = {TAKER + SLIP:.2%} per order")

if __name__ == "__main__":
    main(sys.argv[1])
