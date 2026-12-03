"""
Order execution.

PaperBroker: SIMULATED orders at real prices, fees and slippage included.
Nothing is sent to Kraken. The simulated portfolio is saved to
state/paper_portfolio.json so it survives restarts and reboots.

Orders follow bot/routing.py: a coin that shrinks pays directly for one that
grows (ETH/BTC, SOL/BTC... or through BTC / USDC), and the rest of the
portfolio sits in the cash asset of config.yaml (routing.cash: EUR or USDC).
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bot.config import Config
from bot.routing import Leg, Pair, default_leg_cost, plan

log = logging.getLogger("krakenbot")


@dataclass
class Fill:
    time: str
    side: str        # "buy" or "sell" of `coin`, against `quote`
    coin: str
    qty: float
    price: float     # price of 1 coin, in `quote`
    value: float     # EUR value traded, before fees
    fee: float       # EUR
    reason: str
    quote: str = "EUR"
    # Live orders only: share of the quantity filled by the post-only limit
    # orders (maker fee); the rest went through the market-order fallback
    # (taker fee, twice as much). None = simulated order (maker assumed).
    maker_share: float | None = None


@dataclass
class PaperPortfolio:
    cash: float                  # EUR
    qty: dict[str, float]        # every other asset: basket coins, USDC, hubs...
    peak: float
    start_value: float
    started_at: str
    last_trade_time: str | None = None
    fills: list[dict] = field(default_factory=list)


def execution_stats(fills: list[dict], since: pd.Timestamp | None = None) -> dict | None:
    """How real orders were filled: maker (limit) vs taker (market fallback).
    The backtests assume the maker fee on every order: a high share of market
    orders makes real results worse than the backtest. None if no real order."""
    real = [f for f in fills if f.get("maker_share") is not None
            and (since is None or pd.Timestamp(f["time"]) >= since)]
    if not real:
        return None
    value = sum(f["value"] for f in real)
    maker_value = sum(f["value"] * f["maker_share"] for f in real)
    return {
        "orders": len(real),
        "maker_share": maker_value / value if value else 0.0,     # by traded value
        "to_market": sum(1 for f in real if f["maker_share"] < 0.999),  # orders that needed the fallback
        "fee_rate": sum(f["fee"] for f in real) / value if value else 0.0,  # fees really paid
    }


def default_pairs(cfg: Config) -> set[Pair]:
    """Pairs assumed when Kraken's list is not known yet: every asset against EUR."""
    return {(a, "EUR") for a in {*cfg.coins, cfg.routing.cash, *cfg.routing.hubs} if a != "EUR"}


class PaperBroker:
    def __init__(self, cfg: Config, path: str | Path = "state/paper_portfolio.json", min_order_eur: float = 5.0):
        self.cfg = cfg
        self.path = Path(path)
        self.min_order_eur = min_order_eur
        self.cost = cfg.costs.fee_rate + cfg.costs.slippage
        self.leg_cost = default_leg_cost(cfg.costs.fee_rate, cfg.costs.slippage, cfg.costs.direct_slippage,
                                         per_pair=cfg.costs.pair_slippage)
        self.pairs: set[Pair] = default_pairs(cfg)  # replaced by Kraken's real list at startup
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

    # Balances of any asset, EUR included.
    def balance(self, asset: str) -> float:
        return self.p.cash if asset == "EUR" else self.p.qty.get(asset, 0.0)

    def _add(self, asset: str, q: float) -> None:
        if asset == "EUR":
            self.p.cash += q
        else:
            self.p.qty[asset] = self.p.qty.get(asset, 0.0) + q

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
        """Move the portfolio towards the target weights (the rest in the cash
        asset), with the orders chosen by bot/routing.py."""
        prices = {**prices, "EUR": 1.0}
        held = {a: self.balance(a) * prices[a] for a in [*self.p.qty, "EUR"] if a in prices}
        legs = plan_rebalance(self.cfg, target, held, prices, self.pairs, self.leg_cost, self.min_order_eur)
        # A coin leaving the basket entirely: its last order takes the whole
        # balance, so no dust is left behind.
        last_leg = {leg.src: i for i, leg in enumerate(legs) if leg.stage == 0}
        start = {a: self.balance(a) for a in [*self.p.qty, "EUR"]}  # before any order
        fills = []
        for i, leg in enumerate(legs):
            base, quote = leg.pair
            sell_all = (leg.src in self.cfg.coins and target[self.cfg.coins.index(leg.src)] == 0
                        and last_leg.get(leg.src) == i)
            # "All" = what was held before this rebalance, not what a hub leg may
            # have added since (that is meant for a later leg).
            q_have = min(self.balance(leg.src), start.get(leg.src, 0.0)) if sell_all else self.balance(leg.src)
            have = q_have * prices[leg.src]
            v = have if sell_all else min(leg.value, have)
            q_src = q_have if sell_all else v / prices[leg.src]
            q_base = v / prices[base]
            if v < self.min_order_eur or q_base < (min_amounts or {}).get(base, 0):
                continue  # too small for Kraken
            fee = v * self.leg_cost(leg.pair)
            self._add(leg.src, -q_src)
            self._add(leg.dst, (v - fee) / prices[leg.dst])
            f = Fill(now.isoformat(), leg.side, base, q_base, prices[base] / prices[quote], v, fee, reason, quote)
            self.p.fills.append(asdict(f))
            fills.append(f)
        if fills:
            self.p.last_trade_time = now.isoformat()
            self.p.fills = self.p.fills[-500:]
        self.save()
        return fills


def plan_rebalance(cfg: Config, target: np.ndarray, held: dict[str, float], prices: dict[str, float],
                   pairs: set[Pair], leg_cost, min_order: float) -> list[Leg]:
    """Orders (legs) from the current holdings (EUR value of each asset) to the
    target weights of the basket coins. Whatever is not in the basket goes to
    the cash asset (cfg.routing.cash); small leftovers are left alone."""
    r = cfg.routing
    cash = r.cash
    if cash not in prices:
        log.warning("No EUR price for %s: EUR is used as cash for this rebalance", cash)
        cash = "EUR"
    total = sum(held.values())
    deltas = {c: target[i] * total - held.get(c, 0.0) for i, c in enumerate(cfg.coins)}
    for a, v in held.items():
        if a not in deltas and a != cash and v >= min_order:
            deltas[a] = -v  # e.g. EUR left over after switching cash to USDC
    deltas[cash] = deltas.get(cash, 0.0) - sum(deltas.values())
    hubs = [h for h in r.hubs if h != "EUR" and h in prices]
    try:
        return plan(deltas, pairs, hubs, leg_cost, min_order, via_cash=None if r.swaps else cash)
    except ValueError as e:  # a pair is missing on Kraken: fall back to EUR, like before
        log.warning("%s: this rebalance goes through EUR", e)
        deltas["EUR"] = deltas.get("EUR", 0.0) + deltas.pop(cash) if cash != "EUR" else deltas["EUR"]
        return plan(deltas, pairs | default_pairs(cfg), [], leg_cost, min_order, via_cash="EUR")
