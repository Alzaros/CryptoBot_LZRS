"""
Live bot: simulated orders by default (MODE=paper), real Kraken orders only
with MODE=live in .env.

Commands:
    python -m bot.live run               # start the bot (systemd runs this)
    python -m bot.live status            # portfolio, weights, P&L
    python -m bot.live pause             # stop trading, keep positions (e.g. before a VPS update)
    python -m bot.live pause --to-eur    # stop trading AND sell everything to the cash asset (USDC)
    python -m bot.live resume            # trade again (also clears a drawdown-guard pause)
    python -m bot.live reset-paper       # paper only: archive the simulated portfolio, start again
                                         # from backtest.initial_capital (stop the service first)

Paper and live keep separate state: state/ for paper, state/live/ for live
(portfolio bookkeeping, equity history, pause file...). The commands above
act on the mode set by MODE in .env.

How a cycle works (every 30 minutes, just after the bar closes):
  1. Fetch the newly closed 30-minute bars from Kraken (public API).
  2. Update the strategy indicators (same code as the backtest).
  3. Drawdown guard: if the portfolio is X% below its peak, sell everything
     to the cash asset (routing.cash, USDC by default), pause, and alert on
     Telegram. Same for the per-coin emergency exit, coin by coin.
  4. At decision time (e.g. midnight UTC for a daily strategy), compute the
     target weights and rebalance if the gap is worth the fees.
  5. Save the state. A daily summary is sent on Telegram at midnight UTC.

On startup, indicators are rebuilt from Kraken history (daily bars, then
30-minute bars since the last daily close), so a restart or a reboot loses
nothing. The portfolio itself is saved on disk after every change.
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from logging.handlers import RotatingFileHandler
from pathlib import Path

import numpy as np
import pandas as pd

from bot import alerts
from bot.broker import PaperBroker, execution_stats
from bot.config import Config, load_config
from bot.emergency import EmergencyExit
from bot.freeze import Freeze
from bot.ensemble import needs_rebalance
from bot.i18n import LanguageFile, t
from bot.ledger import Ledger
from bot.notifier import Notifier
from bot.reconcile import PAUSE_REASON as MISMATCH, Reconciler

log = logging.getLogger("cryptobot")


# ----------------------------------------------------------------------
# Strategy adapter: one interface for all strategy types
# ----------------------------------------------------------------------
class StrategyAdapter:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        if cfg.strategy_type == "ensemble":
            from bot.ensemble import EnsembleStrategy

            self.s, self.threshold = EnsembleStrategy(cfg), cfg.ensemble.rebalance_threshold
        elif cfg.strategy_type == "rotation":
            from bot.rotation import RotationStrategy

            self.s, self.threshold = RotationStrategy(cfg), cfg.rotation.rebalance_threshold
        else:
            from bot.strategy import JumpStrategy

            self.s, self.threshold = JumpStrategy(cfg), 0.0

    def on_bar(self, closes, ts, bar_hours):
        self.s.on_bar(closes, ts, bar_hours)

    @property
    def ready(self) -> bool:
        return self.s.ready

    @property
    def is_decision_bar(self) -> bool:
        return self.s.is_decision_bar

    def target(self, current: np.ndarray, hours_since_trade: float) -> tuple[np.ndarray, str, bool]:
        """Return (target weights, reason, should_trade)."""
        from bot.ensemble import needs_rebalance

        if self.cfg.strategy_type in ("ensemble", "rotation"):
            w, reason = self.s.target_weights()
            return w, reason, needs_rebalance(w, current, self.threshold)
        # "jump": hold one coin (or EUR)
        holding = int(np.argmax(current)) if current.sum() > 0.5 else None
        d = self.s.decide(holding, hours_since_trade / self.cfg.bar_hours)
        w = np.zeros(len(self.cfg.coins))
        if d.target is not None:
            w[d.target] = 1.0
        return w, d.reason, d.target != holding


# ----------------------------------------------------------------------
# Control file (pause / resume)
# ----------------------------------------------------------------------
class Control:
    def __init__(self, path: Path, cash: str = "EUR"):
        self.path = path
        self.cash = cash

    def pause(self, to_eur: bool, reason: str = "manual") -> str:
        self.write(paused=True, to_eur=to_eur, reason=reason)
        if to_eur:
            return t("⏸️ Paused. Positions will be sold to {cash} at the next cycle (max 30 min).", cash=self.cash)
        return t("⏸️ Paused. Positions are kept. Resume with /resume.")

    def resume(self) -> str:
        was = self.read()
        # After a drawdown-guard pause, restart the peak from the current value.
        # After a balance mismatch (deposit, withdrawal...): accept the new balances.
        self.write(paused=False, reset_peak=was.get("reason") in ("drawdown guard", MISMATCH),
                   accept_balances=was.get("reason") == MISMATCH)
        return t("▶️ Resumed: trading restarts at the next cycle.")

    def read(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {"paused": False}

    def write(self, **values) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(values, indent=2))


class EquityHistory:
    """Portfolio value after each cycle (used by reports and charts)."""

    def __init__(self, path: Path):
        self.path = path

    def append(self, time_: pd.Timestamp, value: float, btc_price: float | None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        with open(self.path, "a") as f:
            if new:
                f.write("time,value,btc\n")
            f.write(f"{time_.isoformat()},{value:.4f},{'' if btc_price is None else f'{btc_price:.2f}'}\n")

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=["value", "btc"])
        df = pd.read_csv(self.path, parse_dates=["time"]).set_index("time")
        return df[~df.index.duplicated(keep="last")]


class PriceHistory:
    """Price of every coin after each cycle (long format, so the basket can
    change without breaking the file). Used by the chart and the weekly report."""

    def __init__(self, path: Path):
        self.path = path

    def append(self, time_: pd.Timestamp, prices: dict[str, float]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        with open(self.path, "a") as f:
            if new:
                f.write("time,coin,price\n")
            for coin, px in prices.items():
                f.write(f"{time_.isoformat()},{coin},{px:.8g}\n")

    def load(self) -> pd.DataFrame:
        """One column per coin, one row per cycle."""
        if not self.path.exists():
            return pd.DataFrame()
        df = pd.read_csv(self.path, parse_dates=["time"])
        return df.pivot_table(index="time", columns="coin", values="price", aggfunc="last")


# ----------------------------------------------------------------------
# The bot
# ----------------------------------------------------------------------
def _fill_text(f: dict) -> str:
    """'sell 0.5 ETH @ 0.0312 BTC (1234.56 EUR)' - old fills have no quote: EUR."""
    quote = f.get("quote", "EUR")
    price = f"{f['price']:,.2f}" if quote in ("EUR", "USD", "USDC") else f"{f['price']:.6g}"
    return f"{t(f['side'])} {f['qty']:.6g} {f['coin']} @ {price} {quote} ({f['value']:.2f} EUR)"


def _align(frames: dict[str, pd.DataFrame], coins: list[str]) -> pd.DataFrame:
    """Closes of all coins on their common timestamps."""
    closes = pd.DataFrame({c: frames[c]["close"] for c in coins}).dropna()
    return closes[coins]


class Bot:
    def __init__(self, cfg: Config, market, broker: PaperBroker, notifier: Notifier, state_dir: str | Path = "state"):
        self.cfg = cfg
        self.market = market
        self.broker = broker
        self.notify = notifier
        self.control = Control(Path(state_dir) / "control.json", cfg.routing.cash)
        self.language = LanguageFile(state_dir, cfg.language)
        self.language.load()
        self.history = EquityHistory(Path(state_dir) / "equity.csv")
        self.price_history = PriceHistory(Path(state_dir) / "prices.csv")
        self.heartbeat = Path(state_dir) / "heartbeat"
        self.strategy = StrategyAdapter(cfg)
        self.emergency = EmergencyExit(cfg, Path(state_dir) / "emergency.json")
        self.freeze = Freeze(cfg, state_dir)
        self.reconciler = Reconciler(state_dir)
        self.stale_alert = alerts.Incident(Path(state_dir) / "alert_stale_prices", notifier)
        self.usdc_alert = alerts.Incident(Path(state_dir) / "alert_usdc_peg", notifier)
        self._recent_closes: list[dict] = []
        self.ledger = Ledger(Path(state_dir) / "fills.csv", "live" if getattr(broker, "live", False) else "paper")
        self.last_bar: pd.Timestamp | None = None
        self.last_decision: dict | None = None
        self.prices: dict[str, float] = {}
        self._min_amounts: dict[str, float] = {}
        self.commands = None  # Telegram command loop, started by run_forever
        self._extra_prices: dict[str, float] = {}  # last known EUR price of USDC, hubs...
        self._unpriced: set[str] = set()  # held assets with no EUR price (staked ETH.F, dust...): not managed
        # A decision that could not be carried out (network cut, Kraken error) is
        # tried again at the next cycles instead of waiting a whole day.
        self._pending_decision = False
        self._failed_trades = 0
        self._emergency_retry: list[int] = []  # coins whose emergency sale failed: tried again every cycle

    @property
    def mode(self) -> str:
        """Tag of every Telegram message: real orders or simulated ones."""
        return t("LIVE") if getattr(self.broker, "live", False) else t("PAPER")

    # --- Startup ----------------------------------------------------------
    def warmup(self) -> None:
        """Rebuild indicators from Kraken history: daily bars, then 30-minute bars."""
        coins = self.cfg.coins
        daily = _align({c: self.market.closed_bars(c, "1d", 720) for c in coins}, coins)
        for ts, row in daily.iterrows():
            self.strategy.on_bar(row.to_numpy(), ts, 24)
        last_daily_close = daily.index[-1] + pd.Timedelta(days=1)
        bars = _align({c: self.market.closed_bars(c, self.cfg.timeframe, 720) for c in coins}, coins)
        bars = bars[bars.index >= last_daily_close]
        for ts, row in bars.iterrows():
            self.strategy.on_bar(row.to_numpy(), ts, self.cfg.bar_hours)
            self.emergency.update(row.to_numpy(), ts + pd.Timedelta(hours=self.cfg.bar_hours))
        last = bars if len(bars) else daily
        self.last_bar = last.index[-1]
        self.prices = last.iloc[-1].to_dict()
        try:
            self._min_amounts = {c: self.market.min_amount(c) for c in coins}
        except Exception:  # noqa: BLE001 - not critical, the 5 EUR floor still applies
            log.warning("Could not load Kraken minimum order sizes")
        if hasattr(self.market, "pairs"):
            try:
                self.broker.pairs = self.market.pairs()  # real crypto/crypto pairs (ETH/BTC...)
            except Exception:  # noqa: BLE001 - fall back to EUR pairs only
                log.warning("Could not load Kraken pairs: every order goes through EUR")
        self._update_extra_prices()
        self._emergency_retry = self._unsold_blocked()  # an emergency sale cut short by a restart
        log.info("Warmup done: %d daily + %d 30-min bars, ready=%s", len(daily), len(bars), self.strategy.ready)

    # --- One cycle -----------------------------------------------------------
    def step(self, now: pd.Timestamp | None = None) -> list:
        """Process the bars closed since the last cycle. Returns the fills."""
        now = now or pd.Timestamp.now(tz="UTC")
        coins = self.cfg.coins
        bars = _align({c: self.market.closed_bars(c, self.cfg.timeframe, 50) for c in coins}, coins)
        bars = bars[bars.index > self.last_bar] if self.last_bar is not None else bars
        if bars.empty:
            # Alive but no new prices: say so (the watchdog only sees a dead bot).
            self.heartbeat.write_text(now.isoformat())
            self._check_prices(now)
            return []
        decision_due = False
        for ts, row in bars.iterrows():
            self.strategy.on_bar(row.to_numpy(), ts, self.cfg.bar_hours)
            self.emergency.update(row.to_numpy(), ts + pd.Timedelta(hours=self.cfg.bar_hours))
            # Several bars can arrive in one cycle (late Kraken data, restart):
            # don't miss a decision bar that is not the last one.
            decision_due |= self.strategy.is_decision_bar
        self.last_bar = bars.index[-1]
        self.prices = bars.iloc[-1].to_dict()
        self._recent_closes = (self._recent_closes + [r.to_dict() for _, r in bars.iterrows()])[-alerts.FROZEN_BARS:]
        self._check_prices(now)
        # Remembered before anything can fail below: the bars are consumed now.
        if decision_due:
            self._pending_decision, self._failed_trades = True, 0
        self._update_extra_prices()
        self._reconcile(now)
        if decision_due:  # emergency sales given up earlier get a new round of tries
            self._emergency_retry = self._unsold_blocked()
        try:
            fills = self._decide(now, self._pending_decision)
        finally:  # even if an order failed half-way: the bot's own orders are not a mismatch
            self._save_balances(now)
        self._after_cycle(now)
        return fills

    # --- Market-data alerts ----------------------------------------------------------
    def _check_prices(self, now: pd.Timestamp) -> None:
        """Stale Kraken prices and USDC de-peg (bot/alerts.py). Never blocks a cycle."""
        try:
            last_close = None if self.last_bar is None else self.last_bar + pd.Timedelta(hours=self.cfg.bar_hours)
            self.stale_alert.update(alerts.stale_problem(last_close, now, self._recent_closes),
                                    t("✅ Kraken prices are updating again."))
            if self.cfg.routing.cash == "USDC" or self.broker.p.qty.get("USDC"):
                usd = self.market.usd_price("USDC") if hasattr(self.market, "usd_price") else None
                self.usdc_alert.update(alerts.usdc_problem(usd), t("✅ USDC is back above {limit:.2f} $.",
                                                                   limit=alerts.USDC_MIN_USD))
        except Exception:  # noqa: BLE001 - a monitoring failure must not stop trading
            log.warning("Price checks failed", exc_info=True)

    # --- Reconciliation (live only) -------------------------------------------------
    def _reconcile(self, now: pd.Timestamp) -> None:
        """Compare Kraken's balances with those the bot ended its last cycle
        with. A change the bot did not make pauses it (bot/reconcile.py)."""
        if not getattr(self.broker, "live", False):
            return
        balances = self.broker.balances()
        ctl = self.control.read()
        if ctl.get("accept_balances"):  # /resume after a mismatch
            flow = self.reconciler.external_flow(balances, self.prices)
            self.broker.p.start_value += flow
            self.broker.save()
            self.reconciler.save(balances, now.isoformat())
            self.control.write(**{**ctl, "accept_balances": False})
            log.info("Balance change accepted: %+.2f EUR added to the start value", flow)
            return
        if ctl.get("reason") == MISMATCH and ctl.get("paused"):
            return  # already reported, waiting for /resume
        diffs = self.reconciler.differences(balances, self.prices)
        if not diffs:
            return
        lines = "\n".join(f"{a}: {dq:+.8g} ({eur:+.2f} EUR)" for a, (dq, eur) in diffs.items())
        log.warning("Balance mismatch: %s", diffs)
        self.control.write(paused=True, to_eur=False, reason=MISMATCH)
        self.notify.send(t("🛑 [{mode}] Kraken balances changed without an order from the bot:\n{lines}\n"
                           "Bot paused, positions kept. A deposit or a withdrawal? Send /resume to accept the new "
                           "balances. Otherwise check the orders and the history on Kraken first.",
                           mode=self.mode, lines=lines))

    def _save_balances(self, now: pd.Timestamp) -> None:
        if not getattr(self.broker, "live", False):
            return
        ctl = self.control.read()
        if ctl.get("reason") == MISMATCH and ctl.get("paused"):
            return  # keep the old reference until the change is accepted
        self.reconciler.save(self.broker.balances(), now.isoformat())

    def _update_extra_prices(self) -> None:
        """EUR price of the assets outside the basket that the bot may hold:
        the cash asset (e.g. USDC), the intermediaries, leftovers."""
        r = self.cfg.routing
        extra = {r.cash, *r.hubs, *(a for a, q in self.broker.p.qty.items() if q)} - set(self.cfg.coins) - {"EUR"}
        for a in sorted(extra - self._unpriced):
            try:
                self._extra_prices[a] = self.market.price(a)
            except Exception:  # noqa: BLE001 - keep the last known price
                if a not in self._extra_prices and a not in {r.cash, *r.hubs}:
                    # Never priced: not something the bot bought (staked "ETH.F", dust from another
                    # exchange...). Left out of the portfolio value for good, so it can't look like a drop.
                    log.warning("%s has no EUR price on Kraken: left out of the portfolio", a)
                    self._unpriced.add(a)
                    continue
                log.warning("Could not fetch the EUR price of %s", a)
            if a in self._extra_prices:
                self.prices[a] = self._extra_prices[a]
            elif self.broker.p.qty.get(a):
                # Valuing the portfolio without it would look like a crash and
                # could trigger the drawdown guard: skip this cycle instead.
                raise RuntimeError(f"no EUR price for {a}, which the portfolio holds")

    def _decide(self, now: pd.Timestamp, decision_due: bool | None = None) -> list:
        coins = self.cfg.coins
        p = self.broker.p
        value = self.broker.value(self.prices)
        ctl = self.control.read()

        # Resume after a guard pause: restart the peak from the current value.
        if ctl.get("reset_peak"):
            p.peak = value
            self.control.write(paused=False)
            ctl = {"paused": False}
        p.peak = max(p.peak, value)

        fills = []
        if ctl.get("paused"):
            if ctl.get("to_eur") and self.broker.weights(self.prices).sum() > 0.001:
                fills = self._trade(np.zeros(len(coins)), f"maintenance: move to {self.cfg.routing.cash}", now)
            self.broker.save()
            return fills

        # Drawdown guard (checked every cycle).
        if value < p.peak * (1 - self.cfg.risk.max_drawdown):
            fills = self._trade(np.zeros(len(coins)), f"guard: {value / p.peak - 1:.1%} below peak", now)
            self.control.write(paused=True, to_eur=True, reason="drawdown guard")
            self.notify.send(t(
                "🛑 Drawdown guard: portfolio {value:.2f} EUR, {drop:.1%} below its peak.\n"
                "Everything sold to {cash}, bot paused. Resume with /resume (Telegram) or: python -m bot.live resume",
                value=value, drop=value / p.peak - 1, cash=self.cfg.routing.cash))
            return fills

        # Per-coin emergency exit (checked every cycle).
        bar_close = self.last_bar + pd.Timedelta(hours=self.cfg.bar_hours)
        current = self.broker.weights(self.prices)
        hit = self.emergency.check(current, bar_close)
        if hit:
            reason = self.emergency.reason(hit)
            self.notify.send(t("🚨 {reason}.\nSelling to {cash} now; the other coins are kept.",
                               reason=reason[0].upper() + reason[1:], cash=self.cfg.routing.cash))
            self._failed_trades = 0
            fills = self._emergency_sell(sorted({*hit, *self._emergency_retry}), current, reason, now)
            self.broker.save()
            return fills

        # An emergency sale that failed: try again, the coin is still falling.
        # (check() above ignores it, because a coin is blocked as soon as it is hit.)
        retry = [i for i in self._emergency_retry if self.emergency.is_blocked(i, bar_close) and current[i] > 0.001]
        if retry:
            fills = self._emergency_sell(retry, current, "emergency exit (retry): "
                                         + ", ".join(coins[i] for i in retry), now)
            self.broker.save()
            return fills

        # Strategy decision.
        if decision_due is None:
            decision_due = self.strategy.is_decision_bar
        if self.strategy.ready and decision_due:
            target, reason, should_trade = self.strategy.target(current, self.broker.hours_since_trade(now))
            if self.emergency.enabled:
                blocked, note = self.emergency.apply(target, bar_close)
                if note:
                    target, reason = blocked, reason + note
                    should_trade = needs_rebalance(target, current, self.strategy.threshold)
            log.info("Decision: %s | current %s -> target %s", reason, np.round(current, 3), np.round(target, 3))
            self.last_decision = {"time": bar_close, "reason": reason, "traded": bool(should_trade),
                                  "target": target.copy()}
            # Read by the watchdog: alerts if no daily decision was made.
            (self.heartbeat.parent / "last_decision").write_text(bar_close.isoformat())
            if should_trade:
                fills = self._trade(target, reason, now)
            if not should_trade or self._failed_trades == 0 or self._failed_trades > self.MAX_RETRIES:
                self._pending_decision = False  # done (or given up until the next decision)

        self.broker.save()
        return fills

    def _emergency_sell(self, hit: list[int], current: np.ndarray, reason: str, now: pd.Timestamp) -> list:
        """Sell these coins only. On an order error, they are kept for the next cycles."""
        target = current.copy()
        target[hit] = 0.0
        self._emergency_retry = hit  # kept if _trade itself raises
        fills = self._trade(target, reason, now)
        if self._failed_trades == 0 or self._failed_trades > self.MAX_RETRIES:
            self._emergency_retry = []  # sold (or given up until the next decision)
        return fills

    def _unsold_blocked(self) -> list[int]:
        """Coins blocked by an emergency exit but still held (sale failed), above the minimum order."""
        if self.last_bar is None or not self.emergency.enabled:
            return []
        bar_close = self.last_bar + pd.Timedelta(hours=self.cfg.bar_hours)
        return [i for i, c in enumerate(self.cfg.coins) if self.emergency.is_blocked(i, bar_close)
                and self.broker.balance(c) * self.prices.get(c, 0.0) >= self.broker.min_order_eur]

    def _after_cycle(self, now: pd.Timestamp) -> None:
        """Equity history, heartbeat, daily summary and weekly report."""
        value = self.broker.value(self.prices)
        bar_close = self.last_bar + pd.Timedelta(hours=self.cfg.bar_hours)
        self.history.append(bar_close, value, self.prices.get("BTC"))
        # The cash asset too (USDC): its EUR price explains part of any gap with the backtest.
        recorded = [*self.cfg.coins, *([self.cfg.routing.cash] if self.cfg.routing.cash != "EUR" else [])]
        self.price_history.append(bar_close, {c: self.prices[c] for c in recorded if c in self.prices})
        self.heartbeat.write_text(now.isoformat())
        (self.heartbeat.parent / "last_prices.json").write_text(
            json.dumps({"time": bar_close.isoformat(), "prices": self.prices}))
        if bar_close.hour == 0 and bar_close.minute == 0:
            self.notify.send(self.status_text())
        r = self.cfg.reports
        local = bar_close.tz_convert(r.timezone)
        if local.day_of_week == r.weekly_day and local.hour == r.weekly_hour and local.minute == 0:
            self.notify.send(self.weekly_report(bar_close, with_comparison=True))
            try:
                self.send_chart(t("Weekly chart"))
            except Exception:  # noqa: BLE001 - the chart is a bonus, never block the bot
                log.exception("Weekly chart failed")

    def send_chart(self, caption: str = "") -> str | None:
        h = self.history.load()
        if len(h) < 2:
            return t("📈 Not enough history yet for a chart (one point every 30 minutes).")
        from bot.charts import equity_chart_png

        prices = self.price_history.load()
        prices = prices[[c for c in self.cfg.coins if c in prices]] if len(prices) else None
        self.notify.send_photo(equity_chart_png(h, title=f"CryptoBot_LZRS [{self.mode}]", prices=prices), caption)
        return None

    def orders_text(self, n: int = 10) -> str:
        fills = self.broker.p.fills[-n:][::-1]
        if not fills:
            return t("No orders yet.")
        lines = [t("🧾 Last {n} orders [{mode}]", n=len(fills), mode=self.mode)]
        for f in fills:
            icon = "🟢" if f["side"] == "buy" else "🔴"
            how = "" if f.get("maker_share") is None else (" [maker]" if f["maker_share"] >= 0.999 else
                                                         f" [maker {f['maker_share']:.0%}]")
            lines.append(f"{icon} {f['time'][:16].replace('T', ' ')} {_fill_text(f)}{how}")
        if any(f.get("maker_share") is not None for f in self.broker.p.fills):
            lines.append(self.execution_text())
        return "\n".join(lines)

    def weekly_report(self, at: pd.Timestamp, with_comparison: bool = False) -> str:
        """One Telegram message, in sections: performance vs holding BTC, the
        coins, the orders, paper vs backtest (scheduled report) and the freeze."""
        h = self.history.load()
        if len(h) < 2:
            return t("📅 Weekly report: not enough history yet.")
        week_ago = at - pd.Timedelta(days=7)
        last, first = h.iloc[-1], h.iloc[0]
        past = h[h.index <= week_ago]
        ref = past.iloc[-1] if len(past) else first

        def perf(label, a, b):
            bot_ret = b["value"] / a["value"] - 1
            if pd.notna(a.get("btc")) and pd.notna(b.get("btc")):
                btc_ret = b["btc"] / a["btc"] - 1
                return t("• {label}: bot {bot:+.1%} · BTC {btc:+.1%} (gap {gap:+.1%})",
                         label=label, bot=bot_ret, btc=btc_ret, gap=bot_ret - btc_ret)
            return t("• {label}: bot {bot:+.1%}", label=label, bot=bot_ret)

        dd = (h["value"] / h["value"].cummax() - 1).min()
        sections = [
            t("📅 Weekly report [{mode}] · {value:.2f} EUR", value=last["value"], mode=self.mode),
            "\n".join([t("📈 Performance"), perf(t("7 days"), ref, last),
                       perf(t("Since {date}", date=f"{h.index[0]:%d/%m/%Y}"), first, last),
                       t("• Max drawdown: {dd:+.1%}", dd=dd)]),
        ]
        prices = self.price_history.load()
        if len(prices) >= 2:
            past_p = prices[prices.index <= week_ago]
            ref_p = past_p.iloc[-1] if len(past_p) else prices.iloc[0]
            moves = [f"{c} {prices[c].iloc[-1] / ref_p[c] - 1:+.1%}" for c in self.cfg.coins
                     if c in prices and pd.notna(ref_p[c]) and pd.notna(prices[c].iloc[-1])]
            if moves:
                sections.append(t("🪙 Coins over 7 days") + "\n" + " · ".join(moves))
        n_orders = sum(1 for f in self.broker.p.fills if pd.Timestamp(f["time"]) >= week_ago)
        sections.append("\n".join([t("🧾 Orders this week: {n}", n=n_orders), self.execution_text(week_ago)]))
        if with_comparison and not getattr(self.broker, "live", False):
            sections.append(self.comparison_text())
        since = self.freeze.since()
        if since is not None:
            sections.append(t("🧊 Settings frozen since {date} ({weeks:.1f} weeks of observation)",
                              date=f"{since:%d/%m/%Y}", weeks=max(0.0, (at - since).total_seconds() / (7 * 86400))))
        return "\n\n".join(sections)

    MAX_RETRIES = 4  # a failed rebalance is retried at the next cycles (30 min apart)

    def _trade(self, target: np.ndarray, reason: str, now: pd.Timestamp) -> list:
        value_before = self.broker.value(self.prices)
        fills = self.broker.rebalance(target, self.prices, reason, now, self._min_amounts)
        try:
            self.ledger.append([asdict(f) for f in fills], value_before)
        except Exception:  # noqa: BLE001 - the record must never stop trading; the portfolio file has the fills too
            log.exception("Could not write the orders to the ledger")
        if fills:
            lines = [f"{'🟢' if f.side == 'buy' else '🔴'} {_fill_text(asdict(f))}" for f in fills]
            self.notify.send(t("[{mode}] {reason}\n", reason=reason, mode=self.mode) + "\n".join(lines) +
                             t("\nPortfolio: {value:.2f} EUR", value=self.broker.value(self.prices)))
        errors = getattr(self.broker, "last_errors", None)
        if errors:
            self._failed_trades += 1
            retry = self._failed_trades <= self.MAX_RETRIES
            self.notify.send(t("⚠️ [{mode}] Some orders failed:\n{errors}\n", mode=self.mode,
                               errors="\n".join(errors[:5])) +
                             (t("Trying again at the next cycle (30 min).") if retry else
                              t("Given up until the next decision. Check Kraken.")))
        else:
            self._failed_trades = 0
        return fills

    # --- Reporting -------------------------------------------------------------
    def execution_text(self, since: pd.Timestamp | None = None) -> str:
        """Maker fill rate of the real orders (the backtests assume maker fees)."""
        st = execution_stats(self.broker.p.fills, since)
        if st is None:
            return t("⚙️ Fills: simulated orders (maker fee assumed)")
        return t("⚙️ Fills: {maker:.0%} maker · {market}/{n} orders ended at market · "
                 "fees {fee:.2%} (backtest {assumed:.2%})",
                 maker=st["maker_share"], market=st["to_market"], n=st["orders"], fee=st["fee_rate"],
                 assumed=self.cfg.costs.fee_rate)

    def comparison_text(self) -> str:
        """Paper trading vs the backtest over the same period (bot/compare.py)."""
        from bot.compare import compare, comparison_text, daily_bars

        try:
            c = compare(self.cfg, self.history.path.parent, daily_bars(self.market, self.cfg.coins))
        except ValueError as e:
            return t("🔬 Paper vs backtest: {why}", why=str(e))
        except Exception as e:  # noqa: BLE001 - a report must never stop the bot
            log.exception("Paper vs backtest comparison failed")
            return t("🔬 Paper vs backtest: failed ({error})", error=type(e).__name__)
        return comparison_text(c)

    def status_text(self) -> str:
        p = self.broker.p
        value = self.broker.value(self.prices) if self.prices else p.cash
        perf = value / p.start_value - 1 if p.start_value else 0.0
        lines = [t("📊 CryptoBot_LZRS [{mode}] - {value:.2f} EUR ({perf:+.1%} since {date})",
                   value=value, perf=perf, date=p.started_at[:10], mode=self.mode),
                 t("Peak {peak:.2f} EUR | drawdown {dd:+.1%}", peak=p.peak, dd=value / p.peak - 1 if p.peak else 0.0),
                 f"EUR: {p.cash:.2f}"]
        others = [a for a, q in p.qty.items() if q and a not in self.cfg.coins]
        for c in self.cfg.coins + others:
            q = p.qty.get(c, 0.0)
            if q and c in self.prices:
                lines.append(f"{c}: {q:.6g} ({q * self.prices[c]:.2f} EUR, {q * self.prices[c] / value:.0%})")
        ctl = self.control.read()
        if ctl.get("paused"):
            lines.append(t("⏸️ PAUSED ({reason})", reason=ctl.get("reason", "manual")))
        lines += self._decision_lines()
        if self.emergency.enabled:
            now = pd.Timestamp.now(tz="UTC")
            blocked = [t("{coin} until {until} UTC", coin=c, until=f"{u:%d/%m %H:%M}")
                       for c, u in self.emergency.blocked_until.items() if u > now]
            lines.append(t("🚨 Blocked: ") + ", ".join(blocked) if blocked
                         else t("Emergency exit on: -{drop:.0%} in {hours:.0f} h", drop=self.cfg.risk.emergency_drop,
                                hours=self.cfg.risk.emergency_window_hours))
        return "\n".join(lines)

    def _decision_lines(self) -> list[str]:
        """Last strategy decision, in plain words, and the next one."""
        if not self.strategy.ready:
            return [t("🧠 Strategy still warming up")]
        out = []
        d = self.last_decision
        if d:
            wanted = ", ".join(f"{c} {w:.0%}" for c, w in zip(self.cfg.coins, d["target"]) if w > 0.001) or t("all {cash}", cash=self.cfg.routing.cash)
            verdict = t("orders placed") if d["traded"] else t("no order (gap below the rebalance threshold)")
            out.append(t("🧠 Last decision {time} UTC: target {target} -> {verdict}",
                         time=f"{d['time']:%d/%m %H:%M}", target=wanted, verdict=verdict))
            out.append(f"   {d['reason']}")
        every = getattr(self.strategy.s.cfg, self.cfg.strategy_type, None)
        hours = getattr(every, "decision_every_hours", None)
        if hours and self.last_bar is not None:
            period = int(hours * 3600)
            ts = (self.last_bar + pd.Timedelta(hours=self.cfg.bar_hours)).timestamp()
            nxt = pd.Timestamp((int(ts) // period + 1) * period, unit="s", tz="UTC")
            out.append(t("⏭️ Next decision {time} UTC", time=f"{nxt:%d/%m %H:%M}"))
        return out

    # --- Main loop ---------------------------------------------------------------
    def telegram_handlers(self) -> dict:
        now = lambda: pd.Timestamp.now(tz="UTC")
        help_text = lambda: t("Commands (or use /menu for buttons):\n/status - portfolio and positions\n"
                              "/chart - portfolio curve vs BTC and the basket, and each coin\n"
                              "/report - performance over 7 days and since start, vs holding BTC\n"
                              "/compare - paper trading vs backtest over the same period\n"
                              "/orders - last 10 orders\n"
                              "/pause - stop trading, keep positions\n/pause_eur - stop trading and sell to cash\n"
                              "/resume - trade again\n/lang - English / français\n/help - this message")
        return {
            "/status": self.status_text,
            "/positions": self.status_text,
            "/chart": self.send_chart,
            "/orders": self.orders_text,
            "/report": lambda: self.weekly_report(now()),
            "/compare": self.comparison_text,
            "/pause": lambda: self.control.pause(False, "manual (telegram)"),
            "/pause_eur": lambda: self.control.pause(True, "manual (telegram)"),
            "/resume": self.control.resume,
            "/help": help_text,
            "/start": help_text,
            "/lang_en": lambda: self._set_language("en"),
            "/lang_fr": lambda: self._set_language("fr"),
        }

    def _set_language(self, lang: str) -> str:
        self.language.save(lang)
        if self.commands is not None:
            self.commands.register_commands()  # Telegram's "Menu" list in the new language
        return t("🇬🇧 Messages in English from now on.") if lang == "en" else \
            t("🇫🇷 Messages en français à partir de maintenant.")

    def run_forever(self) -> None:
        import threading

        from bot.notifier import TelegramCommands

        self.warmup()
        since, changed = self.freeze.check()
        if changed:
            self.notify.send(t("🧊 config.yaml changed: the paper-trading observation restarts today ({date}). "
                               "Every change resets the 4-6 weeks needed to judge the strategy.",
                               date=f"{since:%Y-%m-%d}"))
        self.commands = TelegramCommands(self.notify, self.telegram_handlers())
        threading.Thread(target=self.commands.run_forever, daemon=True, name="telegram").start()
        self.notify.send(t("🤖 CryptoBot_LZRS started [{mode}], strategy '{strategy}' on {coins}\n",
                           mode=self.mode, strategy=self.cfg.strategy_type, coins=", ".join(self.cfg.coins)) + self.status_text())
        last_error_alert = 0.0
        while True:
            _sleep_until_next_bar(self.cfg.bar_hours)
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - keep running, alert at most once an hour
                log.exception("Cycle failed")
                if time.time() - last_error_alert > 3600:
                    self.notify.send(t("⚠️ CryptoBot_LZRS error: {error}. The bot keeps running; see logs/bot.log",
                                       error=type(e).__name__))
                    last_error_alert = time.time()


def _sleep_until_next_bar(bar_hours: float, delay_s: int = 60) -> None:
    """Sleep until just after the next bar close (e.g. hh:00:60 / hh:30:60)."""
    period = int(bar_hours * 3600)
    now = time.time()
    time.sleep(period - (now % period) + delay_s)


# ----------------------------------------------------------------------
# Setup helpers and CLI
# ----------------------------------------------------------------------
def env_file_too_open(path: str = ".env") -> bool:
    """True when .env (API keys, Telegram token) is readable by other users."""
    return os.path.exists(path) and bool(os.stat(path).st_mode & 0o077)


def load_env(path: str = ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines). Existing variables win."""
    if not os.path.exists(path):
        return
    if env_file_too_open(path):
        log.warning("%s is readable by other users: run chmod 600 %s", path, path)
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.split(" #")[0].strip().strip('"').strip("'"))


def setup_logging() -> None:
    Path("logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = RotatingFileHandler("logs/bot.log", maxBytes=2_000_000, backupCount=5)
    file_handler.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(file_handler)
    # Under systemd (INVOCATION_ID is set), stdout goes to the journal: writing
    # every line there too would store the logs twice on the VPS disk. Only
    # warnings and errors go to the journal (journalctl -u cryptobot).
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    if os.getenv("INVOCATION_ID"):
        console.setLevel(logging.WARNING)
    log.addHandler(console)


def state_dir_for(mode: str) -> Path:
    """Paper and live never share state: a paper peak must not trigger the
    real drawdown guard, and the live history starts from the real account."""
    return Path("state") / "live" if mode == "live" else Path("state")


def get_mode() -> str:
    mode = os.getenv("MODE", "paper").strip().lower()
    if mode not in ("paper", "live"):
        sys.exit(f"MODE={mode} in .env: use paper (simulated orders) or live (real orders)")
    return mode


def make_broker(cfg: Config, mode: str, state_dir: Path):
    if mode == "paper":
        return PaperBroker(cfg, state_dir / "paper_portfolio.json")
    import ccxt

    from bot.kraken_broker import KrakenBroker

    key, secret = os.getenv("KRAKEN_API_KEY"), os.getenv("KRAKEN_API_SECRET")
    if not (key and secret):
        sys.exit("MODE=live needs KRAKEN_API_KEY and KRAKEN_API_SECRET in .env")
    ex = ccxt.kraken({"apiKey": key, "secret": secret, "enableRateLimit": True})
    return KrakenBroker(cfg, ex, state_dir / "live_portfolio.json")


# Paper files that describe one simulated run. Prices, language and the
# heartbeat are kept: they don't depend on the run.
PAPER_RUN_FILES = ("paper_portfolio.json", "equity.csv", "fills.csv", "emergency.json", "control.json",
                   "freeze.json", "last_decision", "reconcile.json")


def reset_paper(state: Path, now: pd.Timestamp | None = None) -> Path:
    """Move the files of the current paper run to state/archive/<date>/: the
    next start is a fresh simulated portfolio (e.g. at the config freeze, so
    that paper trading and the backtest start from the same point)."""
    now = now or pd.Timestamp.now(tz="UTC")
    dest = state / "archive" / f"paper-{now:%Y%m%d-%H%M%S}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in PAPER_RUN_FILES:
        if (state / name).exists():
            (state / name).replace(dest / name)
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "status", "pause", "resume", "reset-paper"])
    p.add_argument("--to-eur", action="store_true", help="pause: also sell everything to the cash asset (routing.cash, e.g. USDC); the flag name is historical")
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()

    load_env()
    cfg = load_config(args.config)
    mode = get_mode()
    state = state_dir_for(mode)
    control = Control(state / "control.json", cfg.routing.cash)
    LanguageFile(state, cfg.language).load()

    if args.command == "pause":
        print(control.pause(args.to_eur))
        return
    if args.command == "resume":
        print(control.resume())
        return
    if args.command == "reset-paper":
        if mode != "paper":
            sys.exit("reset-paper only works with MODE=paper: the live portfolio is the real Kraken account")
        dest = reset_paper(state)
        print(f"Previous paper run archived in {dest}. Start the bot again: it starts from "
              f"{cfg.backtest.initial_capital:.0f} EUR in cash, with the settings frozen from now on.")
        return

    from bot.market import KrakenMarket

    broker = make_broker(cfg, mode, state)
    if args.command == "status":
        bot = Bot(cfg, KrakenMarket(cfg), broker, Notifier(token="", chat_id=""), state_dir=state)
        coins = cfg.coins
        bot.prices = {c: float(bot.market.closed_bars(c, cfg.timeframe, 2)["close"].iloc[-1]) for c in coins}
        bot._update_extra_prices()
        print(bot.status_text())
        return

    setup_logging()
    if mode == "live":
        log.warning("LIVE MODE: real orders on Kraken")
    bot = Bot(cfg, KrakenMarket(cfg), broker, Notifier(), state_dir=state)
    bot.run_forever()


if __name__ == "__main__":
    main()
