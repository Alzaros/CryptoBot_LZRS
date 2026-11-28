"""
Order execution.

PaperBroker: SIMULATED orders at real prices, fees and slippage included.
Nothing is sent to Kraken. The simulated portfolio is saved to
state/paper_portfolio.json so it survives restarts and reboots.

(A real broker will be added later, and only after an explicit go.)
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bot.config import Config


@dataclass
class Fill:
    time: str
    side: str
    coin: str
    qty: float
    price: float
    value: float
    fee: float
    reason: str


@dataclass
class PaperPortfolio:
    cash: float
    qty: dict[str, float]
    peak: float
    start_value: float
    started_at: str
    last_trade_time: str | None = None
    fills: list[dict] = field(default_factory=list)


class PaperBroker:
    def __init__(self, cfg: Config, path: str | Path = "state/paper_portfolio.json", min_order_eur: float = 5.0):
        self.cfg = cfg
        self.path = Path(path)
        self.min_order_eur = min_order_eur
        self.cost = cfg.costs.fee_rate + cfg.costs.slippage
        if self.path.exists():
            self.p = PaperPortfolio(**json.loads(self.path.read_text()))
            for c in cfg.coins:  # coin added to the basket since last time
                self.p.qty.setdefault(c, 0.0)
        else:
            cap = cfg.backtest.initial_capital
            now = pd.Timestamp.now(tz="UTC").isoformat()
            self.p = PaperPortfolio(cash=cap, qty={c: 0.0 for c in cfg.coins}, peak=cap, start_value=cap, started_at=now)
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.p), indent=2))
        tmp.replace(self.path)  # atomic write: never a half-written file

    def value(self, prices: dict[str, float]) -> float:
        return self.p.cash + sum(q * prices[c] for c, q in self.p.qty.items() if q and c in prices)

    def weights(self, prices: dict[str, float]) -> np.ndarray:
        v = self.value(prices)
        return np.array([self.p.qty.get(c, 0.0) * prices[c] / v for c in self.cfg.coins])

    def hours_since_trade(self, now: pd.Timestamp) -> float:
        if not self.p.last_trade_time:
            return float("inf")
        return (now - pd.Timestamp(self.p.last_trade_time)).total_seconds() / 3600

    def rebalance(self, target: np.ndarray, prices: dict[str, float], reason: str, now: pd.Timestamp,
                  min_amounts: dict[str, float] | None = None) -> list[Fill]:
        """Move the portfolio towards the target weights. Sells first, then buys."""
        min_amounts = min_amounts or {}
        coins = self.cfg.coins
        total = self.value(prices)
        delta = {c: target[i] * total - self.p.qty.get(c, 0.0) * prices[c] for i, c in enumerate(coins)}
        fills = []
        for c in sorted(delta, key=delta.get):  # negatives (sells) first
            dv, px = delta[c], prices[c]
            if dv < 0:
                q = self.p.qty[c] if target[coins.index(c)] == 0 else min(self.p.qty[c], -dv / px)
            else:
                q = min(dv, self.p.cash) / px
            if q <= 0 or q * px < self.min_order_eur or q < min_amounts.get(c, 0):
                continue  # too small for Kraken
            gross = q * px
            fee = gross * self.cost
            if dv < 0:
                self.p.qty[c] -= q
                self.p.cash += gross - fee
                side = "sell"
            else:
                self.p.qty[c] += (gross - fee) / px
                self.p.cash -= gross
                side = "buy"
            f = Fill(now.isoformat(), side, c, q, px, gross, fee, reason)
            self.p.fills.append(asdict(f))
            fills.append(f)
        if fills:
            self.p.last_trade_time = now.isoformat()
            self.p.fills = self.p.fills[-500:]
        self.save()
        return fills
