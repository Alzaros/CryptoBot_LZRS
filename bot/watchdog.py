"""
Watchdog: alerts on Telegram when the bot stops responding.

The bot writes state/heartbeat after every cycle (every 30 minutes). This
script, run every 15 minutes by a systemd timer, sends an alert when the
heartbeat is too old (bot crashed, stuck, VPS network down...), and a
"back to normal" message once it recovers. One alert per incident.

    python -m bot.watchdog            # what the timer runs
"""

import argparse
from pathlib import Path

import pandas as pd

from bot.live import load_env
from bot.notifier import Notifier


def check(state_dir: Path, notifier: Notifier, max_age_min: float = 75, now: pd.Timestamp | None = None) -> str:
    """Returns "ok", "alert", "still_down", "recovered" or "no_heartbeat"."""
    now = now or pd.Timestamp.now(tz="UTC")
    hb, flag = state_dir / "heartbeat", state_dir / "watchdog_alerted"
    if not hb.exists():
        return "no_heartbeat"  # bot never completed a cycle yet
    last = pd.Timestamp(hb.read_text().strip())
    age = (now - last).total_seconds() / 60
    if age > max_age_min:
        if flag.exists():
            return "still_down"
        notifier.send(f"🚨 KrakenBot is not responding: last cycle {age:.0f} min ago ({last:%Y-%m-%d %H:%M} UTC).\n"
                      "Check: sudo systemctl status krakenbot / journalctl -u krakenbot -n 50")
        flag.write_text(now.isoformat())
        return "alert"
    if flag.exists():
        flag.unlink()
        notifier.send("✅ KrakenBot is responding again.")
        return "recovered"
    return "ok"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state-dir", default="state")
    p.add_argument("--max-age", type=float, default=75, help="minutes without a cycle before alerting")
    args = p.parse_args()
    load_env()
    print(check(Path(args.state_dir), Notifier(), args.max_age))


if __name__ == "__main__":
    main()
