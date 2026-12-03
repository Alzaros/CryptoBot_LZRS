"""
Paper trading vs backtest, over the same period.

The backtest is replayed on the prices the bot itself recorded every 30
minutes (state/prices.csv), from the start of the observation (config
freeze, or the start of the paper run if later), with the same starting
capital. The strategy is first warmed up on Kraken's daily bars, exactly
like the bot at startup. Then both are compared:

- performance (and max drawdown),
- number of orders and of rebalances (a rebalance = the orders of one decision;
  the bot may need 2 orders where the backtest counts 1, e.g. TRX -> BTC -> USDC),
- costs paid (fees + slippage).

A large gap means the bot or the backtest is wrong somewhere: better found in
paper trading than with real money. Known, expected differences:
- the backtest holds EUR as cash, the bot holds USDC: the EUR/USD rate moves
  the bot's cash (shown separately when the USDC price is recorded);
- the backtest fills at the next bar's open, the bot at the prices of the
  moment (and through intermediaries when there is no direct pair).
"""

import json
from pathlib import Path

import pandas as pd

from bot.backtest import curve_stats, run_backtest_weights
from bot.config import Config
from bot.i18n import t

# Gaps above these are flagged.
MAX_RETURN_GAP = 0.02      # 2 points of performance
MAX_REBALANCE_GAP = 1      # rebalances


def _load_equity(state: Path) -> pd.Series:
    path = state / "equity.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path, parse_dates=["time"]).set_index("time")
    return df[~df.index.duplicated(keep="last")]["value"]


def _load_prices(state: Path) -> pd.DataFrame:
    path = state / "prices.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["time"])
    return df.pivot_table(index="time", columns="coin", values="price", aggfunc="last")


def _paper_fills(state: Path) -> list[dict]:
    path = state / "paper_portfolio.json"
    if not path.exists():
        return []
    return json.loads(path.read_text()).get("fills", [])


def observation_start(state: Path) -> pd.Timestamp | None:
    """Config freeze date, or the start of the paper run if it is later."""
    starts = []
    freeze = state / "freeze.json"
    if freeze.exists():
        starts.append(pd.Timestamp(json.loads(freeze.read_text())["since"]))
    portfolio = state / "paper_portfolio.json"
    if portfolio.exists():
        starts.append(pd.Timestamp(json.loads(portfolio.read_text())["started_at"]))
    return max(starts) if starts else None


def compare(cfg: Config, state: str | Path, daily: dict[str, pd.DataFrame], start: pd.Timestamp | None = None) -> dict:
    """daily: Kraken daily bars per coin (column "close", indexed by bar open
    time), used to warm the strategy up. Returns the numbers of both sides."""
    if cfg.strategy_type not in ("ensemble", "rotation"):
        raise ValueError(f"comparison only supports the ensemble and rotation strategies, not {cfg.strategy_type}")
    state = Path(state)
    start = start or observation_start(state)
    equity = _load_equity(state)
    prices = _load_prices(state)
    coins = cfg.coins
    if start is None or equity.empty or prices.empty or any(c not in prices for c in coins):
        raise ValueError("not enough paper-trading history yet")
    bar = pd.Timedelta(hours=cfg.bar_hours)
    equity = equity[equity.index >= start]
    # prices.csv is indexed by bar CLOSE time; the backtest works with bar OPEN times.
    closes = prices[coins].dropna()
    closes.index = closes.index - bar
    if len(equity) < 2:
        raise ValueError("not enough paper-trading history yet")

    # 1. Warm up the strategy like the bot does: daily bars, then 30-min bars of the start day.
    from bot.ensemble import EnsembleStrategy
    from bot.rotation import RotationStrategy

    strat = (EnsembleStrategy if cfg.strategy_type == "ensemble" else RotationStrategy)(cfg)
    day0 = start.floor("D")
    d = pd.DataFrame({c: daily[c]["close"] for c in coins}).dropna()
    for ts, row in d[d.index < day0].iterrows():
        strat.on_bar(row.to_numpy(), ts, 24)
    for ts, row in closes[(closes.index >= day0) & (closes.index + bar <= equity.index[0])].iterrows():
        strat.on_bar(row.to_numpy(), ts, cfg.bar_hours)

    # 2. Replay the period. Orders fill at the next bar's open = this bar's close.
    period = closes[closes.index + bar >= equity.index[0]]
    period = period[period.index + bar <= equity.index[-1]]
    if len(period) < 2:
        raise ValueError("not enough recorded prices over the paper-trading period")
    opens = period.shift(1).fillna(period)
    bt = run_backtest_weights(cfg, opens, period, strategy=strat, initial_capital=float(equity.iloc[0]))

    # 3. Paper side.
    fills = [f for f in _paper_fills(state) if pd.Timestamp(f["time"]) >= start]
    early = [f for f in _paper_fills(state) if pd.Timestamp(f["time"]) < start]
    cost_rate = cfg.costs.fee_rate + cfg.costs.slippage
    out = {
        "start": equity.index[0], "end": equity.index[-1],
        "paper": {"return": equity.iloc[-1] / equity.iloc[0] - 1,
                  "max_drawdown": curve_stats(equity)["max_drawdown"],
                  "orders": len(fills), "rebalances": len({f["time"] for f in fills}),
                  "costs": sum(f["fee"] for f in fills)},
        "backtest": {"return": bt.equity.iloc[-1] / bt.equity.iloc[0] - 1,
                     "max_drawdown": curve_stats(bt.equity)["max_drawdown"],
                     "orders": len(bt.trades), "rebalances": len({tr.time for tr in bt.trades}),
                     "costs": sum(tr.value_eur for tr in bt.trades) * cost_rate},
        "started_with_positions": bool(early),
        "usdc_eur": None,
    }
    if "USDC" in prices:
        u = prices["USDC"].dropna()
        u = u[(u.index >= equity.index[0]) & (u.index <= equity.index[-1])]
        if len(u) >= 2:
            out["usdc_eur"] = u.iloc[-1] / u.iloc[0] - 1
    gap = out["paper"]["return"] - out["backtest"]["return"]
    out["gap"] = gap
    out["flagged"] = bool(abs(gap) > MAX_RETURN_GAP or
                          abs(out["paper"]["rebalances"] - out["backtest"]["rebalances"]) > MAX_REBALANCE_GAP)
    return out


def comparison_text(c: dict) -> str:
    p, b = c["paper"], c["backtest"]
    days = (c["end"] - c["start"]).total_seconds() / 86400
    lines = [t("🔬 Paper trading vs backtest, {start} -> {end} ({days:.0f} days)",
               start=f"{c['start']:%Y-%m-%d}", end=f"{c['end']:%Y-%m-%d}", days=days),
             t("Performance: paper {paper:+.2%} | backtest {bt:+.2%} | gap {gap:+.2%}",
               paper=p["return"], bt=b["return"], gap=c["gap"]),
             t("Max drawdown: paper {paper:+.1%} | backtest {bt:+.1%}", paper=p["max_drawdown"], bt=b["max_drawdown"]),
             t("Rebalances: paper {paper} | backtest {bt}  (orders: {po} | {bo})",
               paper=p["rebalances"], bt=b["rebalances"], po=p["orders"], bo=b["orders"]),
             t("Fees + slippage: paper {paper:.2f} EUR | backtest {bt:.2f} EUR", paper=p["costs"], bt=b["costs"])]
    if c.get("usdc_eur") is not None:
        lines.append(t("USDC vs EUR over the period: {move:+.2%} (the backtest holds EUR as cash)", move=c["usdc_eur"]))
    if c.get("started_with_positions"):
        lines.append(t("ℹ️ The paper run started before the freeze, with positions: the backtest starts in cash. "
                       "For a clean comparison: python -m bot.live reset-paper"))
    lines.append(t("⚠️ Large gap: check the bot or the backtest before using real money.") if c["flagged"]
                 else t("✅ Paper trading follows the backtest."))
    return "\n".join(lines)


def daily_bars(market, coins: list[str]) -> dict[str, pd.DataFrame]:
    return {c: market.closed_bars(c, "1d", 720) for c in coins}


