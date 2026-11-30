"""Ordres limites "maker" : quelle part serait exécutée, et à quel prix ?

On rejoue, sur l'historique 1 minute de Bitstamp (BTC/USD, 2022 -> 2026), un
ordre posé chaque jour à 00:00 UTC (heure de décision du bot), à l'achat et à
la vente. L'ordre est posé au dernier prix (approximation du meilleur prix
acheteur / vendeur : l'écart sur BTC est minuscule). Il est considéré exécuté
seulement si le prix passe STRICTEMENT au-delà (hypothèse prudente : on ne
connaît pas notre place dans la file). Option : on re-pose l'ordre au nouveau
prix toutes les `repeg` minutes. Au bout de `wait` minutes, le reste part au
marché (frais taker).

Coût effectif = frais + écart entre le prix obtenu et le prix au moment de la décision.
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
            rows.append(dict(attente_min=wait, repose_min=repeg, sens=side, part_maker=fills / len(c),
                             cout_moyen=c.mean(), cout_median=np.median(c)))
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    g = out.groupby(["attente_min", "repose_min"])[["part_maker", "cout_moyen"]].mean().round(4)
    print("\nMoyenne achat + vente :\n", g.to_string())
    print(f"\nRéférence : ordre au marché direct = {TAKER + SLIP:.2%} par ordre")

if __name__ == "__main__":
    main(sys.argv[1])
