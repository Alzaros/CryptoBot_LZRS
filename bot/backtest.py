"""
Backtest: replays a strategy over historical data, bar by bar.

Rules that keep the result honest:
  - Decisions are made at a bar's CLOSE, using only data known at that time.
  - Orders are filled at the NEXT bar's OPEN (never at the price used to
    decide: that would be cheating).
  - Every order pays Kraken fees + price slippage.
  - Results are always compared with two simple references: holding BTC, and
    holding an equal-weight basket of all coins.
"""

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.config import Config
from bot.strategy import CASH, JumpStrategy


@dataclass
class Trade:
    time: pd.Timestamp
    side: str  # "buy", "sell" or "swap"
    coin: str
    price: float
    value_eur: float  # traded value, before fees
    reason: str


@dataclass
class BacktestResult:
    equity: pd.Series  # portfolio value at each bar
    trades: list[Trade] = field(default_factory=list)
    benchmarks: dict[str, pd.Series] = field(default_factory=dict)
    halted_at: pd.Timestamp | None = None  # when the drawdown guard fired
    cash_share: float = 0.0  # share of time spent in EUR
    emergency_exits: int = 0  # per-coin emergency sells

    # --- Statistics -------------------------------------------------------
    @staticmethod
    def _stats(curve: pd.Series) -> dict:
        return curve_stats(curve)

    def summary(self) -> str:
        lines = []
        start, end = self.equity.index[0], self.equity.index[-1]
        lines.append(f"Period : {start:%Y-%m-%d} -> {end:%Y-%m-%d}")
        lines.append(f"Capital: {self.equity.iloc[0]:.2f} -> {self.equity.iloc[-1]:.2f}")
        lines.append(f"Orders : {len(self.trades)}  |  time in EUR: {self.cash_share:.0%}")
        kinds: dict[str, int] = {}
        for t in self.trades:
            k = t.reason.split(":")[0].split(" ")[0]  # "entry", "jump", "safe", "guard", "trend"...
            kinds[k] = kinds.get(k, 0) + 1
        if kinds:
            lines.append("Orders by reason: " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())))
        if self.halted_at is not None:
            lines.append(f"⚠️ Drawdown guard fired on {self.halted_at:%Y-%m-%d %H:%M}")
        if self.emergency_exits:
            lines.append(f"🚨 Emergency exits: {self.emergency_exits}")
        lines.append("")
        lines.append(f"{'':<14}{'Return':>9}{'Per yr':>8}{'Max DD':>8}{'DD days':>8}{'Sharpe':>7}"
                     f"{'Sortino':>8}{'Calmar':>7}{'Win mo':>7}")
        rows = {"Strategy": self.equity, **self.benchmarks}
        for name, curve in rows.items():
            st = self._stats(curve)
            lines.append(f"{name:<14}{st['return']:>+9.0%}{st['cagr']:>+8.1%}{st['max_drawdown']:>+8.0%}"
                         f"{st['dd_days']:>8.0f}{st['sharpe']:>7.2f}{st['sortino']:>8.2f}{st['calmar']:>7.2f}"
                         f"{st['win_months']:>7.0%}")
        lines.append("DD days = longest time below a previous peak; Calmar = per-year return / max drawdown;")
        lines.append("Win mo = share of months with a gain. Sharpe/Sortino from daily returns, annualised.")
        return "\n".join(lines)

    def yearly(self) -> pd.DataFrame:
        """Return of each calendar year, for the strategy and the references."""
        curves = pd.DataFrame({"Strategy": self.equity, **self.benchmarks})
        last = curves.groupby(curves.index.year).last()
        prev = last.shift(1)
        prev.iloc[0] = curves.iloc[0]
        return last / prev - 1

    def stats(self) -> dict:
        st = self._stats(self.equity)
        st["orders"] = len(self.trades)
        st["cash_time"] = self.cash_share
        return st


def curve_stats(curve: pd.Series) -> dict:
    """Performance and risk metrics of an equity curve."""
    years = (curve.index[-1] - curve.index[0]).total_seconds() / (365.25 * 86400)
    total = curve.iloc[-1] / curve.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else float("nan")
    underwater = curve / curve.cummax() - 1
    max_dd = underwater.min()

    daily = curve.resample("1D").last().dropna()
    rets = daily.pct_change().dropna()
    sd = rets.std()
    sharpe = rets.mean() / sd * np.sqrt(365) if sd > 0 else 0.0
    downside = rets[rets < 0].std()
    sortino = rets.mean() / downside * np.sqrt(365) if downside and downside > 0 else 0.0

    # Longest stretch (in days) spent below a previous peak.
    below = (daily / daily.cummax() - 1) < -1e-9
    longest, start = 0.0, None
    for t, b in below.items():
        if b and start is None:
            start = t
        elif not b and start is not None:
            longest = max(longest, (t - start).days)
            start = None
    if start is not None:
        longest = max(longest, (daily.index[-1] - start).days)

    monthly = curve.resample("ME").last().pct_change().dropna()
    return {
        "return": total, "cagr": cagr, "max_drawdown": max_dd, "dd_days": longest,
        "sharpe": float(sharpe), "sortino": float(sortino),
        "calmar": cagr / abs(max_dd) if max_dd < 0 and np.isfinite(cagr) else 0.0,
        "win_months": float((monthly > 0).mean()) if len(monthly) else 0.0,
    }


def _add_benchmarks(result: BacktestResult, cfg: Config, o: np.ndarray, c: np.ndarray, keep: float) -> None:
    """References: buy at the start and never touch again (one order paid)."""
    times = result.equity.index
    cap = result.equity.iloc[0]  # starting capital
    first_buy = o[1] if len(o) > 1 else c[0]
    if "BTC" in cfg.coins:
        i = cfg.coins.index("BTC")
        result.benchmarks["Hold BTC"] = pd.Series(cap * keep * c[:, i] / first_buy[i], index=times)
    result.benchmarks["Hold basket"] = pd.Series((c / first_buy).mean(axis=1) * cap * keep, index=times)


def run_backtest(cfg: Config, opens: pd.DataFrame, closes: pd.DataFrame) -> BacktestResult:
    """Backtest of the "jump" strategy (all-in on one coin, or all in EUR).

    opens / closes: one row per bar, one column per coin (in cfg.coins order),
                    indexed by timestamp.
    """
    coins = cfg.coins
    if list(closes.columns) != coins or list(opens.columns) != coins:
        raise ValueError("columns must match cfg.coins exactly")
    if len(closes) < 3:
        raise ValueError("not enough bars")

    o = opens.to_numpy(dtype=float)
    c = closes.to_numpy(dtype=float)
    times = closes.index
    keep = 1 - cfg.costs.fee_rate - cfg.costs.slippage  # fraction kept after one order

    strat = JumpStrategy(cfg)
    cash = cfg.backtest.initial_capital
    holding: int | None = CASH
    qty = 0.0  # quantity of the coin held
    bars_since_trade = np.inf
    peak = cash
    halted_at = None
    trades: list[Trade] = []
    equity = np.empty(len(c))
    bars_in_cash = 0

    for t in range(len(c)):
        # Portfolio value at the close of bar t.
        value = cash if holding is CASH else qty * c[t, holding]
        equity[t] = value
        bars_in_cash += holding is CASH
        peak = max(peak, value)

        if t == len(c) - 1 or halted_at is not None:
            continue  # last bar, or bot halted: no more orders

        strat.on_bar(c[t], times[t])
        bars_since_trade += 1

        # Drawdown guard: too much loss since the peak -> everything to EUR and stop.
        if value < peak * (1 - cfg.risk.max_drawdown):
            target, reason = CASH, f"guard: {value / peak - 1:.1%} below peak"
            halted_at = times[t]
        else:
            d = strat.decide(holding, bars_since_trade)
            target, reason = d.target, d.reason

        if target == holding:
            continue

        # Fill at the next bar's open.
        fill_time = times[t + 1]
        if holding is not CASH and target is not CASH and strat.is_direct(holding, target):
            # Direct pair (e.g. SOL -> BTC): a single order.
            gross = qty * o[t + 1, holding]
            trades.append(Trade(fill_time, "swap", f"{coins[holding]}>{coins[target]}", o[t + 1, target], gross, reason))
            qty = gross * (1 - strat.cost_direct) / o[t + 1, target]
            holding, bars_since_trade = target, 0
            continue
        if holding is not CASH:
            price = o[t + 1, holding]
            gross = qty * price
            cash = gross * keep
            trades.append(Trade(fill_time, "sell", coins[holding], price, gross, reason))
            qty, holding = 0.0, CASH
        if target is not CASH:
            price = o[t + 1, target]
            trades.append(Trade(fill_time, "buy", coins[target], price, cash, reason))
            qty = cash * keep / price
            cash, holding = 0.0, target
        bars_since_trade = 0

    result = BacktestResult(pd.Series(equity, index=times), trades, halted_at=halted_at,
                            cash_share=bars_in_cash / len(c))
    _add_benchmarks(result, cfg, o, c, keep)
    return result


def run_backtest_weights(cfg: Config, opens: pd.DataFrame, closes: pd.DataFrame, strategy=None,
                         initial_capital: float | None = None) -> BacktestResult:
    """Backtest of weight-based strategies ("ensemble", "rotation"):
    partial positions in several coins at once.

    Same honesty rules: decide at the close, fill at the next open, fees +
    slippage on every traded amount.

    strategy: an already warmed-up strategy (e.g. to replay the paper-trading
    period, bot/compare.py); initial_capital overrides backtest.initial_capital.
    """
    from bot.emergency import EmergencyExit
    from bot.ensemble import EnsembleStrategy, needs_rebalance
    from bot.rotation import RotationStrategy

    coins = cfg.coins
    if list(closes.columns) != coins or list(opens.columns) != coins:
        raise ValueError("columns must match cfg.coins exactly")
    o = opens.to_numpy(dtype=float)
    c = closes.to_numpy(dtype=float)
    times = closes.index
    cost = cfg.costs.fee_rate + cfg.costs.slippage
    if cfg.strategy_type == "rotation":
        strat_cls, thr, max_w = RotationStrategy, cfg.rotation.rebalance_threshold, 1 / cfg.rotation.top_n
    else:
        strat_cls, thr, max_w = EnsembleStrategy, cfg.ensemble.rebalance_threshold, min(1.0, cfg.ensemble.exposure / len(coins))
    if thr >= max_w:
        warnings.warn(
            f"rebalance_threshold={thr} >= {max_w:.0%}: no coin can exceed {max_w:.0%} of the "
            "portfolio, so the bot will never place an order",
            stacklevel=2,
        )

    strat = strategy or strat_cls(cfg)
    emergency = EmergencyExit(cfg)
    n_emergency = 0
    bar = pd.Timedelta(hours=cfg.bar_hours)
    cash = initial_capital or cfg.backtest.initial_capital
    qty = np.zeros(len(coins))
    peak = cash
    halted_at = None
    trades: list[Trade] = []
    equity = np.empty(len(c))
    cash_weight_sum = 0.0

    for t in range(len(c)):
        value = cash + float(qty @ c[t])
        equity[t] = value
        peak = max(peak, value)
        cash_weight_sum += cash / value if value > 0 else 1.0
        if t == len(c) - 1 or halted_at is not None:
            continue

        strat.on_bar(c[t], times[t])
        close_time = times[t] + bar
        emergency.update(c[t], close_time)
        current = qty * c[t] / value
        forced = False
        if value < peak * (1 - cfg.risk.max_drawdown):
            target, reason = np.zeros(len(coins)), f"guard: {value / peak - 1:.1%} below peak"
            halted_at = times[t]
        elif hit := emergency.check(current, close_time):
            # Sell only the collapsing coins, keep the others as they are.
            target = current.copy()
            target[hit] = 0.0
            reason, forced = emergency.reason(hit), True
            n_emergency += 1
        elif strat.ready and strat.is_decision_bar:
            target, reason = strat.target_weights()
            target, note = emergency.apply(target, close_time)
            reason += note
        else:
            continue

        # Only rebalance when the gap is meaningful (or when everything must be sold).
        if halted_at is None and not forced and not needs_rebalance(target, current, thr):
            continue

        # Fill at the next open: sells first, then buys.
        price = o[t + 1]
        value_open = cash + float(qty @ price)
        if forced:  # emergency: sell the hit coins only, touch nothing else
            target = qty * price / value_open
            target[hit] = 0.0
        delta_val = target * value_open - qty * price
        for i in np.argsort(delta_val):  # sells (negative) first
            dv = delta_val[i]
            if abs(dv) < 1e-9 or (dv > 0 and cash <= 0):
                continue
            if dv < 0:
                q = min(qty[i], -dv / price[i])
                qty[i] -= q
                cash += q * price[i] * (1 - cost)
                trades.append(Trade(times[t + 1], "sell", coins[i], price[i], q * price[i], reason))
            else:
                spend = min(dv, cash)
                qty[i] += spend * (1 - cost) / price[i]
                cash -= spend
                trades.append(Trade(times[t + 1], "buy", coins[i], price[i], spend, reason))

    result = BacktestResult(pd.Series(equity, index=times), trades, halted_at=halted_at,
                            cash_share=cash_weight_sum / len(c), emergency_exits=n_emergency)
    _add_benchmarks(result, cfg, o, c, 1 - cost)
    return result


def backtest(cfg: Config, opens: pd.DataFrame, closes: pd.DataFrame) -> BacktestResult:
    """Run the right backtest for cfg.strategy_type."""
    if cfg.strategy_type in ("ensemble", "rotation"):
        return run_backtest_weights(cfg, opens, closes)
    return run_backtest(cfg, opens, closes)
