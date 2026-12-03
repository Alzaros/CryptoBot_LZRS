"""
Configuration freeze: the paper-trading observation period only counts while
the settings stay the same.

Every change to the strategy, the basket, the risk limits, the costs or the
routing restarts the 4-6 weeks of out-of-sample observation (SOL, XRP and TRX
were picked knowing their past: only prices seen after the freeze are a fair
test). The bot keeps a fingerprint of those settings in state/freeze.json:

    {"fingerprint": "...", "since": "2026-12-03T00:00:00+00:00", "history": [...]}

At startup, if the fingerprint changed, it says so on Telegram and the
observation restarts from that moment. Settings that cannot change a trade
(Telegram language, report time, the frozen_since note itself) are left out.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

from bot.config import Config

# Settings that do not change what the bot trades.
IGNORED = {"language", "frozen_since", "reports"}


def fingerprint(cfg: Config) -> str:
    data = cfg.model_dump(mode="json", exclude=IGNORED)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


class Freeze:
    def __init__(self, cfg: Config, state_dir: str | Path):
        self.cfg = cfg
        self.path = Path(state_dir) / "freeze.json"

    def read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def since(self) -> pd.Timestamp | None:
        s = self.read().get("since")
        return pd.Timestamp(s) if s else None

    def check(self, now: pd.Timestamp | None = None) -> tuple[pd.Timestamp, bool]:
        """Record the current settings. Returns (observation start, changed):
        changed is True when the settings differ from the frozen ones."""
        now = now or pd.Timestamp.now(tz="UTC")
        fp = fingerprint(self.cfg)
        data = self.read()
        if data.get("fingerprint") == fp:
            return pd.Timestamp(data["since"]), False
        if not data:  # first run with a freeze: start at the declared date (if not in the future)
            declared = self.cfg.frozen_since
            start = pd.Timestamp(declared, tz="UTC") if declared else now
            self._write({"fingerprint": fp, "since": min(start, now).isoformat(), "history": []})
            return min(start, now), False
        history = data.get("history", []) + [{"fingerprint": data.get("fingerprint"), "since": data.get("since"),
                                               "until": now.isoformat()}]
        self._write({"fingerprint": fp, "since": now.isoformat(), "history": history[-20:]})
        return now, True

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2))
