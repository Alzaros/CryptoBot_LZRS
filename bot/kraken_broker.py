"""
REAL order execution on Kraken (prepared, NOT enabled).

bot/live.py refuses to start in live mode for now: this class only exists so
it can be reviewed and tested before any real money is involved.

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

import logging
import time

import numpy as np
import pandas as pd

from bot.broker import Fill, default_pairs, plan_rebalance
from bot.config import Config
from bot.routing import default_leg_cost

log = logging.getLogger("krakenbot")


class KrakenBroker:
    def __init__(self, cfg: Config, exchange, sleep=time.sleep, poll_s: float = 10):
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

    def symbol(self, coin: str) -> str:
        return f"{coin}/{self.cfg.quote}"

    # --- Portfolio ------------------------------------------------------------
    def balances(self) -> dict[str, float]:
        total = self.ex.fetch_balance().get("total", {})
        return {k: float(v or 0) for k, v in total.items()}

    def _held(self, prices: dict[str, float], b: dict[str, float] | None = None) -> dict[str, float]:
        """EUR value of every asset held that has a price (EUR, coins, USDC...)."""
        b = self.balances() if b is None else b
        prices = {**prices, "EUR": 1.0}
        return {a: q * prices[a] for a, q in b.items() if q and a in prices}

    def value(self, prices: dict[str, float]) -> float:
        return sum(self._held(prices).values())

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
        b = self.balances()
        legs = plan_rebalance(self.cfg, target, self._held(prices, b), prices, self.pairs, self.leg_cost,
                              self.min_order_eur)
        last_leg = {leg.src: i for i, leg in enumerate(legs) if leg.stage == 0}
        fills = []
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
                b = self.balances()  # the next leg may spend what this one received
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
