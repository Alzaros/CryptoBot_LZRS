"""
REAL order execution on Kraken. Used by bot/live.py only with MODE=live in
.env (the default is MODE=paper, simulated orders).

The bot manages the WHOLE account: every asset with a EUR price (EUR, the
basket coins, USDC...). Balances are read from Kraken; the bookkeeping that
Kraken does not keep (peak value for the drawdown guard, start value, last
trade time, order history) is saved in state/live/live_portfolio.json, with
the same layout as the paper portfolio so the rest of the bot works unchanged.

Order logic, per order:
  1. Round the quantity to Kraken's precision and skip orders below Kraken's
     minimum size.
  2. Try a post-only LIMIT order at the best bid (buy) / best ask (sell):
     maker fee (0.40% at Kraken Pro tier 1) instead of taker (0.80%), no
     slippage. Every `limit_reprice_s` seconds, an unfilled order is cancelled
     and re-posted at the new best price.
  3. If not fully filled after `limit_order_wait_s` seconds, send a MARKET
     order for the remainder.
  Replay on 2022-2026 BTC minute data (research/maker_fill.py): 2 min without
  re-posting -> ~80% filled as maker; 10 min re-posting every 2 min -> ~100%.
Orders are planned by bot/routing.py: a coin that shrinks pays directly for
one that grows (ETH/BTC...), or through BTC / USDC when there is no direct
pair. Legs out of an intermediary run after the legs that fill it.
"""

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from bot.broker import Fill, PaperPortfolio, default_pairs, plan_rebalance
from bot.config import Config
from bot.routing import default_leg_cost

log = logging.getLogger("krakenbot")


class KrakenBroker:
    live = True

    def __init__(self, cfg: Config, exchange, path: str | Path | None = None, sleep=time.sleep,
                 poll_s: float = 10, balance_ttl_s: float = 60):
        self.cfg = cfg
        self.ex = exchange  # an authenticated ccxt.kraken instance
        self.sleep = sleep
        self.poll_s = poll_s
        markets = self.ex.load_markets() or {}
        self.pairs = {(m["base"], m["quote"]) for m in markets.values()
                      if "base" in m and m.get("active", True) is not False} or default_pairs(cfg)
        self.leg_cost = default_leg_cost(cfg.costs.fee_rate, cfg.costs.slippage, cfg.costs.direct_slippage,
                                         per_pair=cfg.costs.pair_slippage)
        self.min_order_eur = 5.0
        self.path = Path(path) if path else None
        self.balance_ttl_s = balance_ttl_s
        self._balances: dict[str, float] | None = None
        self._balances_at = 0.0
        if self.path and self.path.exists():
            self.p = PaperPortfolio(**json.loads(self.path.read_text()))
        else:  # values set at the first valuation, with real prices
            self.p = PaperPortfolio(cash=0.0, qty={}, peak=0.0, start_value=0.0,
                                    started_at=pd.Timestamp.now(tz="UTC").isoformat())

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.p), indent=2))
        tmp.replace(self.path)  # atomic write

    def refresh(self, force: bool = False) -> dict[str, float]:
        """Kraken balances, cached for balance_ttl_s (several reads per cycle)."""
        if force or self._balances is None or time.monotonic() - self._balances_at > self.balance_ttl_s:
            self._balances = self.balances()
            self._balances_at = time.monotonic()
            self.p.cash = self._balances.get("EUR", 0.0)
            self.p.qty = {a: q for a, q in self._balances.items() if a != "EUR" and q}
        return self._balances

    def balance(self, asset: str) -> float:
        return self.refresh().get(asset, 0.0)

    def hours_since_trade(self, now: pd.Timestamp) -> float:
        if not self.p.last_trade_time:
            return float("inf")
        return (now - pd.Timestamp(self.p.last_trade_time)).total_seconds() / 3600

    def symbol(self, coin: str) -> str:
        return f"{coin}/{self.cfg.quote}"

    # --- Portfolio ------------------------------------------------------------
    def balances(self) -> dict[str, float]:
        total = self.ex.fetch_balance().get("total", {})
        return {k: float(v or 0) for k, v in total.items()}

    def _held(self, prices: dict[str, float], b: dict[str, float] | None = None) -> dict[str, float]:
        """EUR value of every asset held that has a price (EUR, coins, USDC...)."""
        b = self.refresh() if b is None else b
        prices = {**prices, "EUR": 1.0}
        return {a: q * prices[a] for a, q in b.items() if q and a in prices}

    def value(self, prices: dict[str, float]) -> float:
        v = sum(self._held(prices).values())
        if not self.p.start_value and v > 0:  # first valuation of this account
            self.p.start_value = self.p.peak = v
            self.save()
        return v

    def weights(self, prices: dict[str, float]) -> np.ndarray:
        held = self._held(prices)
        v = sum(held.values())
        return np.array([held.get(c, 0.0) / v for c in self.cfg.coins])

    # --- Orders ---------------------------------------------------------------
    def rebalance(self, target: np.ndarray, prices: dict[str, float], reason: str, now: pd.Timestamp,
                  min_amounts: dict[str, float] | None = None) -> list[Fill]:
        """Orders chosen by bot/routing.py: direct crypto/crypto pairs when they
        exist, otherwise through BTC / USDC; the rest goes to routing.cash."""
        prices = {**prices, "EUR": 1.0}
        b = self.refresh(force=True)
        legs = plan_rebalance(self.cfg, target, self._held(prices, b), prices, self.pairs, self.leg_cost,
                              self.min_order_eur)
        last_leg = {leg.src: i for i, leg in enumerate(legs) if leg.stage == 0}
        fills = []
        try:
            for i, leg in enumerate(legs):
                base, quote = leg.pair
                have = b.get(leg.src, 0.0)
                if leg.side == "sell":  # we give the base
                    sell_all = (leg.src in self.cfg.coins and target[self.cfg.coins.index(leg.src)] == 0
                                and last_leg.get(leg.src) == i)
                    qty = have if sell_all else min(have, leg.value / prices[base])
                else:  # we give the quote to get the base; keep a margin for fees
                    qty = min(leg.value, have * prices[quote] * 0.995) / prices[base]
                fill = self._execute(leg.symbol, side=leg.side, qty=qty, reason=reason, now=now, prices=prices)
                if fill:
                    fills.append(fill)
                    b = self.refresh(force=True)  # the next leg may spend what this one received
        finally:  # keep the record of the orders done, even if a later one fails
            if fills:
                self.p.fills = (self.p.fills + [asdict(f) for f in fills])[-500:]
                self.p.last_trade_time = now.isoformat()
            self.save()
        return fills

    def _execute(self, sym: str, side: str, qty: float, reason: str, now: pd.Timestamp,
                 prices: dict[str, float]) -> Fill | None:
        base, quote = sym.split("/")
        market = self.ex.market(sym)
        min_qty = float(((market.get("limits") or {}).get("amount") or {}).get("min") or 0)
        qty = float(self.ex.amount_to_precision(sym, qty)) if qty > 0 else 0.0
        if qty <= 0 or qty < min_qty:
            return None

        filled, cost, fee = 0.0, 0.0, 0.0
        wait = self.cfg.costs.limit_order_wait_s
        reprice = self.cfg.costs.limit_reprice_s or wait
        deadline = time.monotonic() + wait
        while wait > 0 and time.monotonic() < deadline:
            left = float(self.ex.amount_to_precision(sym, qty - filled)) if qty - filled > 0 else 0.0
            if left < max(min_qty, 1e-12):
                break
            # Post at the best price on OUR side of the book: we wait for the
            # market to come to us and pay the maker fee.
            book = self.ex.fetch_order_book(sym, limit=5)
            price = book["bids"][0][0] if side == "buy" else book["asks"][0][0]
            order = self.ex.create_order(sym, "limit", side, left, price, {"postOnly": True})
            repost_at = min(deadline, time.monotonic() + reprice)
            while True:
                order = self.ex.fetch_order(order["id"], sym)
                if order.get("status") in ("closed", "canceled", "expired", "rejected") or time.monotonic() >= repost_at:
                    break
                self.sleep(self.poll_s)
            if order.get("status") == "open":
                # Price moved away: cancel and re-post at the new best price.
                self.ex.cancel_order(order["id"], sym)
                order = self.ex.fetch_order(order["id"], sym)
            filled += float(order.get("filled") or 0)
            cost += float(order.get("cost") or 0)
            fee += float((order.get("fee") or {}).get("cost") or 0)

        remaining = float(self.ex.amount_to_precision(sym, qty - filled)) if qty - filled > 0 else 0.0
        if remaining >= max(min_qty, 1e-12):
            m = self.ex.create_order(sym, "market", side, remaining)
            m = self.ex.fetch_order(m["id"], sym)
            filled += float(m.get("filled") or 0)
            cost += float(m.get("cost") or 0)
            fee += float((m.get("fee") or {}).get("cost") or 0)

        if filled <= 0:
            return None
        avg = cost / filled
        to_eur = prices.get(quote, 1.0)  # cost and fee are in the quote currency
        log.info("LIVE %s %.8g %s @ %.8g %s (fee %.6g %s)", side, filled, base, avg, quote, fee, quote)
        return Fill(now.isoformat(), side, base, filled, avg, cost * to_eur, fee * to_eur, reason, quote)
