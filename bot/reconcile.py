"""
Balance reconciliation (live mode only).

After each cycle the bot saves the Kraken balances it ends with
(state/live/reconcile.json). At the next cycle, before anything else, it
reads Kraken again: between two cycles, only the bot's own orders should
move the balances. Any other change (a deposit, a withdrawal, an order placed
by hand, a Kraken adjustment, a bug in the bot's bookkeeping) pauses the bot
with a Telegram alert, before the drawdown guard can mistake a withdrawal for
a crash.

To accept the change (e.g. after a deposit), use /resume: the new balances
become the reference, the peak restarts from the current value and the
deposit / withdrawal is added to / removed from the start value, so the
"since start" performance stays right.

Changes worth less than max(1 EUR, 0.5% of the portfolio) are ignored
(staking rewards, rounding).
"""

import json
from pathlib import Path

PAUSE_REASON = "balance mismatch"


class Reconciler:
    def __init__(self, state_dir: str | Path, min_eur: float = 1.0, min_share: float = 0.005):
        self.path = Path(state_dir) / "reconcile.json"
        self.min_eur = min_eur
        self.min_share = min_share

    def reference(self) -> dict[str, float] | None:
        try:
            return json.loads(self.path.read_text())["balances"]
        except (OSError, ValueError, KeyError):
            return None

    def save(self, balances: dict[str, float], time_: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"time": time_, "balances": {a: q for a, q in balances.items() if q}}, indent=2))
        tmp.replace(self.path)

    def differences(self, balances: dict[str, float], prices: dict[str, float]) -> dict[str, tuple[float, float]]:
        """{asset: (quantity change, EUR value of the change)} for the changes
        that matter. Assets without a EUR price are ignored (staked ETH.F...)."""
        ref = self.reference()
        if ref is None:
            return {}
        prices = {**prices, "EUR": 1.0}
        value = sum(q * prices[a] for a, q in balances.items() if a in prices)
        limit = max(self.min_eur, self.min_share * value)
        out = {}
        for a in sorted(set(ref) | set(balances)):
            if a not in prices:
                continue
            dq = balances.get(a, 0.0) - ref.get(a, 0.0)
            if abs(dq * prices[a]) > limit:
                out[a] = (dq, dq * prices[a])
        return out

    def external_flow(self, balances: dict[str, float], prices: dict[str, float]) -> float:
        """EUR value of everything that came in (+) or went out (-) since the
        reference, at today's prices (price moves of the held coins cancel out)."""
        ref = self.reference() or {}
        prices = {**prices, "EUR": 1.0}
        return sum((balances.get(a, 0.0) - ref.get(a, 0.0)) * prices[a] for a in set(ref) | set(balances)
                   if a in prices)
