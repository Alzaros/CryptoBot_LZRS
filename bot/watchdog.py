"""
Watchdog: alerts on Telegram when the bot stops responding or misses its
strategy decision.

Runs every 15 minutes from a systemd timer, as a SEPARATE process: it still
alerts when the bot itself is dead.

Two checks, each with one alert per incident and a "back to normal" message:
  1. Heartbeat: the bot writes state/heartbeat after every cycle (every 30 min).
     Too old -> the bot crashed, is stuck, or the VPS lost its network.
  2. Decision: the bot writes state/last_decision after each strategy decision
     (once a day). Older than the decision interval + a margin -> the daily
     decision was missed although the bot may still be running. Skipped while
     the bot is paused (no decisions on purpose).

    python -m bot.watchdog            # what the timer runs
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from bot.i18n import LanguageFile, t
from bot.live import load_env
from bot.notifier import Notifier


def _incident(flag: Path, problem: str | None, notifier: Notifier, now: pd.Timestamp, recovered_msg: str) -> str:
    """One alert per incident, then one message when it is over."""
    if problem:
        if flag.exists():
            return "still_down"
        notifier.send(problem)
        flag.write_text(now.isoformat())
        return "alert"
    if flag.exists():
        flag.unlink()
        notifier.send(recovered_msg)
        return "recovered"
    return "ok"


def check(state_dir: Path, notifier: Notifier, max_age_min: float = 75, now: pd.Timestamp | None = None) -> str:
    """Heartbeat check. Returns "ok", "alert", "still_down", "recovered" or "no_heartbeat"."""
    now = now or pd.Timestamp.now(tz="UTC")
    hb = state_dir / "heartbeat"
    if not hb.exists():
        return "no_heartbeat"  # bot never completed a cycle yet
    last = pd.Timestamp(hb.read_text().strip())
    age = (now - last).total_seconds() / 60
    problem = None
    if age > max_age_min:
        problem = t("🚨 CryptoBot_LZRS is not responding: last cycle {age:.0f} min ago ({last} UTC).\n"
                    "Check: sudo systemctl status krakenbot / journalctl -u krakenbot -n 50",
                    age=age, last=f"{last:%Y-%m-%d %H:%M}")
    return _incident(state_dir / "watchdog_alerted", problem, notifier, now, t("✅ CryptoBot_LZRS is responding again."))


def check_decision(state_dir: Path, notifier: Notifier, every_hours: float = 24, margin_hours: float = 2,
                   now: pd.Timestamp | None = None) -> str:
    """Daily decision check. Returns "ok", "alert", "still_down", "recovered",
    "paused" or "no_decision" (no decision recorded yet, e.g. fresh install)."""
    now = now or pd.Timestamp.now(tz="UTC")
    control = state_dir / "control.json"
    if control.exists() and json.loads(control.read_text()).get("paused"):
        return "paused"
    f = state_dir / "last_decision"
    if not f.exists():
        return "no_decision"
    last = pd.Timestamp(f.read_text().strip())
    age_h = (now - last).total_seconds() / 3600
    problem = None
    if age_h > every_hours + margin_hours:
        problem = t("⚠️ CryptoBot_LZRS missed its strategy decision: last one {age:.0f} h ago ({last} UTC), "
                    "one expected every {every:.0f} h.\nCheck: journalctl -u krakenbot -n 100",
                    age=age_h, last=f"{last:%Y-%m-%d %H:%M}", every=every_hours)
    return _incident(state_dir / "watchdog_decision_alerted", problem, notifier, now,
                     t("✅ CryptoBot_LZRS made its strategy decision again."))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--state-dir", default=None, help="default: state/ (MODE=paper) or state/live/ (MODE=live)")
    p.add_argument("--max-age", type=float, default=75, help="minutes without a cycle before alerting")
    args = p.parse_args()
    load_env()
    from bot.config import load_config
    from bot.live import get_mode, state_dir_for

    args.state_dir = args.state_dir or str(state_dir_for(get_mode()))

    cfg = load_config(args.config)
    LanguageFile(args.state_dir, cfg.language).load()
    every = getattr(cfg, cfg.strategy_type, cfg.strategy).decision_every_hours
    notifier = Notifier()
    print("heartbeat:", check(Path(args.state_dir), notifier, args.max_age))
    print("decision:", check_decision(Path(args.state_dir), notifier, every))


if __name__ == "__main__":
    main()
