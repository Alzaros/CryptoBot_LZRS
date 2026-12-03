"""
Market-data alerts, checked by the bot every cycle. One Telegram alert per
incident, then one message when it is over (the flag file in state/ keeps
the incident open across restarts).

- Stale prices: no new closed 30-minute bar from Kraken for a while, or a
  coin whose price has not moved at all for hours. The bot is alive but
  blind: its decisions and safety exits rely on these prices. (A dead bot is
  caught by the watchdog instead.)
- USDC de-peg: the cash is held in USDC, a dollar stablecoin issued by
  Circle. Alert when 1 USDC is worth less than USDC_MIN_USD dollars.
"""

from pathlib import Path

import pandas as pd

from bot.i18n import t

STALE_AFTER = pd.Timedelta(minutes=90)  # 3 bars of 30 min
FROZEN_BARS = 8                         # same close 8 times in a row = 4 hours without a move
USDC_MIN_USD = 0.98


class Incident:
    def __init__(self, flag: Path, notifier):
        self.flag = flag
        self.notify = notifier

    def update(self, problem: str | None, recovered: str) -> str:
        if problem:
            if self.flag.exists():
                return "still_down"
            self.notify.send(problem)
            self.flag.parent.mkdir(parents=True, exist_ok=True)
            self.flag.write_text(problem)
            return "alert"
        if self.flag.exists():
            self.flag.unlink()
            self.notify.send(recovered)
            return "recovered"
        return "ok"


def stale_problem(last_bar_close: pd.Timestamp | None, now: pd.Timestamp, recent: list[dict]) -> str | None:
    """Why the prices look stuck, or None. `recent` = closes of the last cycles."""
    if last_bar_close is not None and now - last_bar_close > STALE_AFTER:
        return t("📉 No new prices from Kraken for {minutes:.0f} min (last bar closed {last} UTC). "
                 "Decisions and safety exits are on hold until prices come back.",
                 minutes=(now - last_bar_close).total_seconds() / 60, last=f"{last_bar_close:%d/%m %H:%M}")
    if len(recent) >= FROZEN_BARS:
        last = recent[-FROZEN_BARS:]
        frozen = [c for c in last[-1] if all(r.get(c) == last[-1][c] for r in last)]
        if frozen:
            return t("📉 Price of {coins} unchanged for {hours:.0f} h: Kraken data may be stuck.",
                     coins=", ".join(frozen), hours=FROZEN_BARS / 2)
    return None


def usdc_problem(usd_price: float | None) -> str | None:
    if usd_price is not None and usd_price < USDC_MIN_USD:
        return t("💵 USDC is worth {price:.4f} $ (alert below {limit:.2f} $): the stablecoin is losing its peg. "
                 "The bot keeps its cash in USDC: consider /pause and check the news about Circle.",
                 price=usd_price, limit=USDC_MIN_USD)
    return None
