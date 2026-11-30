"""
REAL order execution on Kraken (prepared, NOT enabled).

bot/live.py refuses to start in live mode for now: this class only exists so
it can be reviewed and tested before any real money is involved.

Order logic, per coin:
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
Sells are executed before buys so the EUR is available.
"""

import logging
import time

import numpy as np
import pandas as pd

from bot.broker import Fill
from bot.config import Config

log = logging.getLogger("krakenbot")


class KrakenBroker:
    def __init__(self, cfg: Config, exchange, sleep=time.sleep, poll_s: float = 10):
        self.cfg = cfg
        self.ex = exchange  # an authenticated ccxt.kraken instance
        self.sleep = sleep
        self.poll_s = poll_s
        self.ex.load_markets()

    def symbol(self, coin: str) -> str:
        return f"{coin}/{self.cfg.quote}"

    # --- Portfolio ------------------------------------------------------------
    def balances(self) -> dict[str, float]:
        total = self.ex.fetch_balance().get("total", {})
        return {k: float(v or 0) for k, v in total.items()}

    def value(self, prices: dict[str, float]) -> float:
        b = self.balances()
        return b.get(self.cfg.quote, 0.0) + sum(b.get(c, 0.0) * prices[c] for c in self.cfg.coins)

    def weights(self, prices: dict[str, float]) -> np.ndarray:
        b = self.balances()
        v = b.get(self.cfg.quote, 0.0) + sum(b.get(c, 0.0) * prices[c] for c in self.cfg.coins)
        return np.array([b.get(c, 0.0) * prices[c] / v for c in self.cfg.coins])

    # --- Orders ---------------------------------------------------------------
    def rebalance(self, target: np.ndarray, prices: dict[str, float], reason: str, now: pd.Timestamp,
                  min_amounts: dict[str, float] | None = None) -> list[Fill]:
        b = self.balances()
        cash = b.get(self.cfg.quote, 0.0)
        total = cash + sum(b.get(c, 0.0) * prices[c] for c in self.cfg.coins)
        deltas = {c: target[i] * total - b.get(c, 0.0) * prices[c] for i, c in enumerate(self.cfg.coins)}
        fills = []
        for coin in sorted(deltas, key=deltas.get):  # sells first
            dv = deltas[coin]
            side = "sell" if dv < 0 else "buy"
            qty = b.get(coin, 0.0) if side == "sell" and target[self.cfg.coins.index(coin)] == 0 else abs(dv) / prices[coin]
            if side == "buy":
                qty = min(qty, cash * 0.995 / prices[coin])  # keep a margin for fees
            fill = self._execute(coin, side, qty, reason, now)
            if fill:
                fills.append(fill)
                cash += fill.value - fill.fee if side == "sell" else -(fill.value + fill.fee)
        return fills

    def _execute(self, coin: str, side: str, qty: float, reason: str, now: pd.Timestamp) -> Fill | None:
        sym = self.symbol(coin)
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
        log.info("LIVE %s %.8g %s @ %.2f (fee %.4f)", side, filled, coin, avg, fee)
        return Fill(now.isoformat(), side, coin, filled, avg, cost, fee, reason)
