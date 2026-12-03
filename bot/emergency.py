"""
Per-coin emergency exit (the "LUNA" scenario).

The strategy only decides once a day, but a coin can collapse in a few hours.
This check runs on EVERY bar (every 30 minutes):

- if a coin we hold has fallen more than `emergency_drop` (e.g. 20%) from its
  highest close of the last `emergency_window_hours` (e.g. 24 h), it is sold
  right away to the cash asset of config.yaml (routing.cash, USDC by default:
  not a taxable sale in France). Orders follow bot/routing.py, e.g. TRX goes
  through BTC because there is no TRX/USDC pair. EUR is only a last resort,
  when no route to the cash asset exists (a Kraken pair missing, or no USDC
  price yet): an emergency sale must not be blocked by tax concerns;
- it is then blocked for `emergency_cooldown_hours` (e.g. 72 h): the strategy
  cannot buy it back during that time, even if its trend still looks good.

The other coins are not touched. Used by both the backtest and the bot.
"""

import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from bot.config import Config


class EmergencyExit:
    def __init__(self, cfg: Config, state_path: str | Path | None = None):
        r = cfg.risk
        self.coins = cfg.coins
        self.drop = r.emergency_drop
        self.window = pd.Timedelta(hours=r.emergency_window_hours)
        self.cooldown = pd.Timedelta(hours=r.emergency_cooldown_hours)
        self.recent: deque[tuple[pd.Timestamp, np.ndarray]] = deque()
        self.blocked_until: dict[str, pd.Timestamp] = {}
        self.state_path = Path(state_path) if state_path else None
        self._load()

    @property
    def enabled(self) -> bool:
        return bool(self.drop)

    def update(self, closes, close_time: pd.Timestamp) -> None:
        """Record one closed bar (close_time = end of the bar)."""
        if not self.enabled:
            return
        self.recent.append((close_time, np.asarray(closes, dtype=float)))
        while self.recent and self.recent[0][0] < close_time - self.window:
            self.recent.popleft()

    def drops(self) -> np.ndarray:
        """Fall of each coin from its highest close in the window (0.2 = -20%)."""
        if not self.recent:
            return np.zeros(len(self.coins))
        highs = np.max([c for _, c in self.recent], axis=0)
        return 1 - self.recent[-1][1] / highs

    def check(self, current: np.ndarray, now: pd.Timestamp) -> list[int]:
        """Coins held (weight > 0.1%) that just crossed the limit. They are
        blocked for the cooldown."""
        if not self.enabled:
            return []
        d = self.drops()
        hit = [i for i in range(len(self.coins))
               if current[i] > 0.001 and d[i] >= self.drop and not self.is_blocked(i, now)]
        for i in hit:
            self.blocked_until[self.coins[i]] = now + self.cooldown
        if hit:
            self._save()
        return hit

    def is_blocked(self, i: int, now: pd.Timestamp) -> bool:
        until = self.blocked_until.get(self.coins[i])
        return until is not None and now < until

    def apply(self, target: np.ndarray, now: pd.Timestamp) -> tuple[np.ndarray, str]:
        """Zero the target of blocked coins. Returns (target, note)."""
        blocked = [i for i in range(len(self.coins)) if self.is_blocked(i, now)]
        if not blocked:
            return target, ""
        t = target.copy()
        t[blocked] = 0.0
        names = ", ".join(f"{self.coins[i]} until {self.blocked_until[self.coins[i]]:%d/%m %H:%M}" for i in blocked)
        return t, f" | blocked after emergency exit: {names}"

    def reason(self, hit: list[int]) -> str:
        d = self.drops()
        parts = ", ".join(f"{self.coins[i]} {-d[i]:.0%}" for i in hit)
        return (f"emergency exit: {parts} in {self.window.total_seconds() / 3600:.0f} h, "
                f"blocked {self.cooldown.total_seconds() / 3600:.0f} h")

    # --- Persistence (bot only) ------------------------------------------------
    def _load(self) -> None:
        if self.state_path and self.state_path.exists():
            data = json.loads(self.state_path.read_text())
            self.blocked_until = {k: pd.Timestamp(v) for k, v in data.items()}

    def _save(self) -> None:
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps({k: v.isoformat() for k, v in self.blocked_until.items()}))
