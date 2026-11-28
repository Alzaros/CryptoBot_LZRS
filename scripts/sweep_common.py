"""Helpers shared by the sweep scripts."""

import pandas as pd

PCT_COLS = ["return", "cagr", "max_drawdown", "period_1", "period_2", "vs_btc_1", "vs_btc_2", "worst_vs_btc"]


def period_return(curve: pd.Series, split: str, part: int) -> float:
    x = curve.loc[:split] if part == 1 else curve.loc[split:]
    return x.iloc[-1] / x.iloc[0] - 1


def summarize(result, split: str) -> dict:
    """Stats of one backtest, with returns cut out of ONE continuous run
    (no cold restart at the start of period 2)."""
    st = result.stats()
    btc = next(iter(result.benchmarks.values()))
    p1, p2 = period_return(result.equity, split, 1), period_return(result.equity, split, 2)
    return {
        "return": st["return"], "cagr": st["cagr"], "max_drawdown": st["max_drawdown"],
        "orders": st["orders"], "cash_time": st["cash_time"], "period_1": p1, "period_2": p2,
        "vs_btc_1": p1 - period_return(btc, split, 1), "vs_btc_2": p2 - period_return(btc, split, 2),
    }


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in PCT_COLS:
        if col in out:
            out[col] = out[col].map(lambda x: f"{x:+.0%}")
    if "cash_time" in out:
        out["cash_time"] = out["cash_time"].map(lambda x: f"{x:.0%}")
    return out


def report(df: pd.DataFrame, split: str, top: int, params: list[str], csv_name: str) -> pd.DataFrame:
    """Print the ranking, the robustness count and a per-parameter analysis."""
    df = df.copy()
    df["worst_vs_btc"] = df[["vs_btc_1", "vs_btc_2"]].min(axis=1)
    df = df.sort_values("worst_vs_btc", ascending=False)
    df.to_csv(csv_name, index=False)

    print(f"Period 1: start -> {split}   |   Period 2: {split} -> end")
    print("Ranked by 'worst_vs_btc' = gap with holding BTC over the WORSE of the two periods\n")
    print(fmt(df.head(top)).to_string(index=False))
    print(f"\n{int((df['worst_vs_btc'] > 0).sum())}/{len(df)} settings beat holding BTC over BOTH periods.")
    print(f"Median of all settings: return {df['return'].median():+.0%}, max drawdown {df['max_drawdown'].median():+.0%}")

    print("\n=== PER-PARAMETER ANALYSIS (median over all settings with that value) ===")
    for col in params:
        g = df.groupby(col)[["return", "max_drawdown", "worst_vs_btc", "orders"]].median()
        robust = df.groupby(col)["worst_vs_btc"].apply(lambda s: (s > 0).mean())
        g = fmt(g)
        g["orders"] = g["orders"].map(lambda x: f"{float(x):.0f}")
        g["robust_share"] = robust.map(lambda x: f"{x:.0%}")
        print(f"\n-- {col} --")
        print(g.to_string())
    print(f"\nFull table saved to {csv_name}")
    return df
