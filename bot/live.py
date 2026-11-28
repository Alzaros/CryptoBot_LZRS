"""
Live bot (paper trading for now).

Commands:
    python -m bot.live run               # start the bot (systemd runs this)
    python -m bot.live status            # portfolio, weights, P&L
    python -m bot.live pause             # stop trading, keep positions (e.g. before a VPS update)
    python -m bot.live pause --to-eur    # stop trading AND sell everything to EUR
    python -m bot.live resume            # trade again (also clears a drawdown-guard pause)

How a cycle works (every 30 minutes, just after the bar closes):
  1. Fetch the newly closed 30-minute bars from Kraken (public API).
  2. Update the strategy indicators (same code as the backtest).
  3. Drawdown guard: if the portfolio is X% below its peak, sell everything
     to EUR, pause, and alert on Telegram.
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
from logging.handlers import RotatingFileHandler
from pathlib import Path

import numpy as np
import pandas as pd

from bot.broker import PaperBroker
from bot.config import Config, load_config
from bot.notifier import Notifier

log = logging.getLogger("krakenbot")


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
    def __init__(self, path: Path):
        self.path = path

    def read(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {"paused": False}

    def write(self, **values) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(values, indent=2))


# ----------------------------------------------------------------------
# The bot
# ----------------------------------------------------------------------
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
        self.control = Control(Path(state_dir) / "control.json")
        self.strategy = StrategyAdapter(cfg)
        self.last_bar: pd.Timestamp | None = None
        self.prices: dict[str, float] = {}
        self._min_amounts: dict[str, float] = {}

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
        last = bars if len(bars) else daily
        self.last_bar = last.index[-1]
        self.prices = last.iloc[-1].to_dict()
        try:
            self._min_amounts = {c: self.market.min_amount(c) for c in coins}
        except Exception:  # noqa: BLE001 - not critical, the 5 EUR floor still applies
            log.warning("Could not load Kraken minimum order sizes")
        log.info("Warmup done: %d daily + %d 30-min bars, ready=%s", len(daily), len(bars), self.strategy.ready)

    # --- One cycle -----------------------------------------------------------
    def step(self, now: pd.Timestamp | None = None) -> list:
        """Process the bars closed since the last cycle. Returns the fills."""
        now = now or pd.Timestamp.now(tz="UTC")
        coins = self.cfg.coins
        bars = _align({c: self.market.closed_bars(c, self.cfg.timeframe, 50) for c in coins}, coins)
        bars = bars[bars.index > self.last_bar] if self.last_bar is not None else bars
        if bars.empty:
            return []
        for ts, row in bars.iterrows():
            self.strategy.on_bar(row.to_numpy(), ts, self.cfg.bar_hours)
        self.last_bar = bars.index[-1]
        self.prices = bars.iloc[-1].to_dict()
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
                fills = self._trade(np.zeros(len(coins)), "maintenance: move to EUR", now)
            self.broker.save()
            return fills

        # Drawdown guard (checked every cycle).
        if value < p.peak * (1 - self.cfg.risk.max_drawdown):
            fills = self._trade(np.zeros(len(coins)), f"guard: {value / p.peak - 1:.1%} below peak", now)
            self.control.write(paused=True, to_eur=True, reason="drawdown guard")
            self.notify.send(
                f"🛑 Drawdown guard: portfolio {value:.2f} EUR, {value / p.peak - 1:.1%} below its peak.\n"
                "Everything sold to EUR, bot paused. Resume with: python -m bot.live resume"
            )
            return fills

        # Strategy decision.
        if self.strategy.ready and self.strategy.is_decision_bar:
            current = self.broker.weights(self.prices)
            target, reason, should_trade = self.strategy.target(current, self.broker.hours_since_trade(now))
            log.info("Decision: %s | current %s -> target %s", reason, np.round(current, 3), np.round(target, 3))
            if should_trade:
                fills = self._trade(target, reason, now)

        self.broker.save()
        if (self.last_bar + pd.Timedelta(hours=self.cfg.bar_hours)).hour == 0 and \
                (self.last_bar + pd.Timedelta(hours=self.cfg.bar_hours)).minute == 0:
            self.notify.send(self.status_text())
        return fills

    def _trade(self, target: np.ndarray, reason: str, now: pd.Timestamp) -> list:
        fills = self.broker.rebalance(target, self.prices, reason, now, self._min_amounts)
        if fills:
            lines = [f"{'🟢' if f.side == 'buy' else '🔴'} {f.side.upper()} {f.qty:.6g} {f.coin} @ {f.price:,.2f} "
                     f"({f.value:.2f} EUR)" for f in fills]
            self.notify.send(f"[PAPER] {reason}\n" + "\n".join(lines) +
                             f"\nPortfolio: {self.broker.value(self.prices):.2f} EUR")
        return fills

    # --- Reporting -------------------------------------------------------------
    def status_text(self) -> str:
        p = self.broker.p
        value = self.broker.value(self.prices) if self.prices else p.cash
        perf = value / p.start_value - 1
        lines = [f"📊 KrakenBot [PAPER] - {value:.2f} EUR ({perf:+.1%} since {p.started_at[:10]})",
                 f"Peak {p.peak:.2f} EUR | drawdown {value / p.peak - 1:+.1%}",
                 f"EUR: {p.cash:.2f}"]
        for c in self.cfg.coins:
            q = p.qty.get(c, 0.0)
            if q and c in self.prices:
                lines.append(f"{c}: {q:.6g} ({q * self.prices[c]:.2f} EUR, {q * self.prices[c] / value:.0%})")
        ctl = self.control.read()
        if ctl.get("paused"):
            lines.append(f"⏸️ PAUSED ({ctl.get('reason', 'manual')})")
        return "\n".join(lines)

    # --- Main loop ---------------------------------------------------------------
    def run_forever(self) -> None:
        self.warmup()
        self.notify.send(f"🤖 KrakenBot started [PAPER], strategy '{self.cfg.strategy_type}' "
                         f"on {', '.join(self.cfg.coins)}\n" + self.status_text())
        last_error_alert = 0.0
        while True:
            _sleep_until_next_bar(self.cfg.bar_hours)
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - keep running, alert at most once an hour
                log.exception("Cycle failed")
                if time.time() - last_error_alert > 3600:
                    self.notify.send(f"⚠️ KrakenBot error: {type(e).__name__}. The bot keeps running; see logs/bot.log")
                    last_error_alert = time.time()


def _sleep_until_next_bar(bar_hours: float, delay_s: int = 60) -> None:
    """Sleep until just after the next bar close (e.g. hh:00:60 / hh:30:60)."""
    period = int(bar_hours * 3600)
    now = time.time()
    time.sleep(period - (now % period) + delay_s)


# ----------------------------------------------------------------------
# Setup helpers and CLI
# ----------------------------------------------------------------------
def load_env(path: str = ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines). Existing variables win."""
    if not os.path.exists(path):
        return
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
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(file_handler)
    log.addHandler(console)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "status", "pause", "resume"])
    p.add_argument("--to-eur", action="store_true", help="pause: also sell everything to EUR")
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()

    load_env()
    cfg = load_config(args.config)
    control = Control(Path("state") / "control.json")

    if args.command == "pause":
        control.write(paused=True, to_eur=args.to_eur, reason="manual")
        print("Paused." + (" Positions will be sold to EUR at the next cycle (max 30 min)." if args.to_eur else
                           " Positions are kept. Resume with: python -m bot.live resume"))
        return
    if args.command == "resume":
        was = control.read()
        control.write(paused=False, reset_peak=bool(was.get("reason") == "drawdown guard"))
        print("Resumed: trading restarts at the next cycle.")
        return

    mode = os.getenv("MODE", "paper").lower()
    if mode != "paper":
        sys.exit("Only MODE=paper is available for now. Live trading will be added after paper validation.")

    from bot.market import KrakenMarket

    broker = PaperBroker(cfg)
    if args.command == "status":
        bot = Bot(cfg, KrakenMarket(cfg), broker, Notifier(token="", chat_id=""))
        coins = cfg.coins
        bot.prices = {c: float(bot.market.closed_bars(c, cfg.timeframe, 2)["close"].iloc[-1]) for c in coins}
        print(bot.status_text())
        return

    setup_logging()
    bot = Bot(cfg, KrakenMarket(cfg), broker, Notifier())
    bot.run_forever()


if __name__ == "__main__":
    main()
