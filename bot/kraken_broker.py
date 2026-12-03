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
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from bot.broker import Fill, PaperPortfolio, default_pairs, plan_rebalance
from bot.config import Config
from bot.routing import default_leg_cost

log = logging.getLogger("krakenbot")

# Kraken "userref" put on every order of the bot, so that orders left open by a
# crash can be found and cancelled without touching orders placed by hand.
BOT_USERREF = 4207
# Rebalances that may sell to EUR when the cash asset is not EUR (a sale to
# EUR is taxable in France): only the safety exits. A normal strategy
# rebalance that would need one is refused instead.
URGENT_REASONS = ("guard", "emergency", "maintenance")
# Margin on top of the taker fee when sizing a buy: the price can move between
# the moment the order is sized and the moment it fills.
BUY_PRICE_MARGIN = 0.003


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
        self._free: dict[str, float] = {}
        self._balances_at = 0.0
        # The Telegram thread reads balances while the main loop trades: one
        # call to Kraken at a time (Kraken rejects private calls whose nonce
        # goes backwards, which concurrent calls can cause).
        self._lock = threading.RLock()
        self.last_errors: list[str] = []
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
        """Kraken balances (total, including what open orders hold), cached for
        balance_ttl_s (several reads per cycle). While the main loop is placing
        orders, another thread (Telegram /status) gets the cached balances
        instead of waiting for the orders to finish."""
        stale = self._balances is None or time.monotonic() - self._balances_at > self.balance_ttl_s
        if not (force or stale):
            return self._balances
        if not self._lock.acquire(blocking=self._balances is None or force):
            return self._balances  # busy trading: the cached balances will do
        try:
            raw = self.ex.fetch_balance()
            total = {k: float(v or 0) for k, v in (raw.get("total") or {}).items()}
            free = raw.get("free") or {}
            self._free = {k: float(free[k] or 0) if free.get(k) is not None else q for k, q in total.items()}
            self._balances = total
            self._balances_at = time.monotonic()
            self.p.cash = total.get("EUR", 0.0)
            self.p.qty = {a: q for a, q in total.items() if a != "EUR" and q}
        finally:
            self._lock.release()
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
        return dict(self.refresh(force=True))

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
        return np.array([held.get(c, 0.0) / v if v else 0.0 for c in self.cfg.coins])

    # --- Orders ---------------------------------------------------------------
    def rebalance(self, target: np.ndarray, prices: dict[str, float], reason: str, now: pd.Timestamp,
                  min_amounts: dict[str, float] | None = None) -> list[Fill]:
        """Orders chosen by bot/routing.py: direct crypto/crypto pairs when they
        exist, otherwise through BTC / USDC; the rest goes to routing.cash.

        A leg that fails (Kraken error, minimum not met...) does not stop the
        others: later legs are sized from the real balances. The failures are
        listed in self.last_errors, so the bot can alert and try again.
        """
        prices = {**prices, "EUR": 1.0}
        self.last_errors = []
        fills: list[Fill] = []
        with self._lock:
            try:
                self.cancel_bot_orders()  # left open by a crash or a network cut
                b = self.refresh(force=True)
                start = dict(b)  # balances before any order of this rebalance
                legs = plan_rebalance(self.cfg, target, self._held(prices, b), prices, self.pairs, self.leg_cost,
                                      self.min_order_eur)
                taxable = sorted({leg.src for leg in legs if leg.dst == "EUR"})
                if taxable and self.cfg.routing.cash != "EUR" and not reason.startswith(URGENT_REASONS):
                    raise RuntimeError(f"this rebalance would sell {', '.join(taxable)} to EUR (taxable) although "
                                       f"cash is {self.cfg.routing.cash}: refused")
                last_leg = {leg.src: i for i, leg in enumerate(legs) if leg.stage == 0}
                for i, leg in enumerate(legs):
                    base, quote = leg.pair
                    have = self._free.get(leg.src, b.get(leg.src, 0.0))
                    try:
                        if leg.side == "sell":  # we give the base
                            sell_all = (leg.src in self.cfg.coins and target[self.cfg.coins.index(leg.src)] == 0
                                        and last_leg.get(leg.src) == i)
                            # "All" = what was held before this rebalance, not what a hub
                            # leg may have added since (it is meant for a later leg).
                            qty = min(have, start.get(leg.src, 0.0)) if sell_all else min(have, leg.value / prices[base])
                            fill = self._execute(leg.symbol, "sell", qty, reason, now, prices)
                        else:  # we give the quote to get the base
                            budget = min(leg.value / prices[quote], have)  # in quote units
                            qty = budget * prices[quote] / prices[base]
                            fill = self._execute(leg.symbol, "buy", qty, reason, now, prices, budget=budget)
                    except Exception as e:  # noqa: BLE001 - one failed leg must not hide the others
                        log.exception("Order %s %s failed", leg.side, leg.symbol)
                        self.last_errors.append(f"{leg.side} {leg.symbol}: {type(e).__name__}: {str(e)[:200]}")
                        b = self.refresh(force=True)
                        continue
                    if fill:
                        fills.append(fill)
                        b = self.refresh(force=True)  # the next leg may spend what this one received
            except Exception as e:  # noqa: BLE001 - planning or balance read failed: nothing more to do
                log.exception("Rebalance failed")
                self.last_errors.append(f"{type(e).__name__}: {str(e)[:300]}")
            finally:  # keep the record of the orders done, even if a later one fails
                if fills:
                    self.p.fills = (self.p.fills + [asdict(f) for f in fills])[-500:]
                    self.p.last_trade_time = now.isoformat()
                self.save()
        return fills

    def cancel_bot_orders(self) -> int:
        """Cancel the bot's own orders still open (e.g. after a crash mid-order).
        Orders placed by hand on Kraken are left alone."""
        n = 0
        for o in self.ex.fetch_open_orders():
            ref = (o.get("info") or {}).get("userref")
            if ref is not None and str(ref) == str(BOT_USERREF):
                log.warning("Cancelling a bot order left open: %s %s %s", o.get("side"), o.get("amount"), o.get("symbol"))
                self._cancel(o["id"], o.get("symbol"))
                n += 1
        return n

    def _cancel(self, oid: str, sym: str | None) -> dict:
        """Cancel an order and return its final state. It may have filled or
        expired in the meantime: Kraken then refuses the cancel, which is fine."""
        try:
            self.ex.cancel_order(oid, sym)
        except Exception as e:  # noqa: BLE001 - checked just below
            log.info("Cancel of order %s refused (%s): checking its state", oid, type(e).__name__)
        for _ in range(5):
            order = self.ex.fetch_order(oid, sym)
            if order.get("status") != "open":
                return order
            self.sleep(2)
        # Never place another order while this one may still fill.
        raise RuntimeError(f"order {oid} on {sym} is still open after cancelling it")

    def _wait_closed(self, oid: str, sym: str, timeout_s: float = 60) -> dict:
        """A market order fills at once, but Kraken may report it a moment later."""
        end = time.monotonic() + timeout_s
        order = self.ex.fetch_order(oid, sym)
        while order.get("status") == "open" and time.monotonic() < end:
            self.sleep(2)
            order = self.ex.fetch_order(oid, sym)
        if order.get("status") == "open":
            order = self._cancel(oid, sym)
        return order

    def _execute(self, sym: str, side: str, qty: float, reason: str, now: pd.Timestamp,
                 prices: dict[str, float], budget: float | None = None) -> Fill | None:
        """One leg: post-only limit orders re-posted at the best price, then a
        market order for what is left. For a buy, `budget` (in quote units) caps
        what is spent, fees included, so Kraken never answers "insufficient funds"."""
        base, quote = sym.split("/")
        market = self.ex.market(sym)
        min_qty = float(((market.get("limits") or {}).get("amount") or {}).get("min") or 0)
        taker = self.cfg.costs.taker_fee_rate

        def affordable(q: float, price: float, spent: float, fee_rate: float) -> float:
            if side != "buy" or budget is None:
                return q
            return min(q, max(0.0, budget - spent) / (price * (1 + fee_rate + BUY_PRICE_MARGIN)))

        def rounded(q: float) -> float:
            return float(self.ex.amount_to_precision(sym, q)) if q > 0 else 0.0

        def too_small(q: float, price: float) -> bool:
            # Below Kraken's minimum, or a leftover not worth an order (dust).
            return q < max(min_qty, 1e-12) or (filled > 0 and q * price * prices.get(quote, 1.0) < self.min_order_eur)

        if rounded(qty) <= 0 or rounded(qty) < min_qty:
            return None

        filled, cost, fee = 0.0, 0.0, 0.0
        wait = self.cfg.costs.limit_order_wait_s
        reprice = self.cfg.costs.limit_reprice_s or wait
        deadline = time.monotonic() + wait
        while wait > 0 and time.monotonic() < deadline:
            # Post at the best price on OUR side of the book: we wait for the
            # market to come to us and pay the maker fee.
            book = self.ex.fetch_order_book(sym, limit=5)
            price = book["bids"][0][0] if side == "buy" else book["asks"][0][0]
            left = rounded(affordable(qty - filled, price, cost + fee, self.cfg.costs.fee_rate))
            if too_small(left, price):
                break
            # userref: if the bot dies before cancelling it, the order is found and
            # cancelled before the next rebalance (cancel_bot_orders).
            order = self.ex.create_order(sym, "limit", side, left, price, {"postOnly": True, "userref": BOT_USERREF})
            repost_at = min(deadline, time.monotonic() + reprice)
            try:
                while True:
                    order = self.ex.fetch_order(order["id"], sym)
                    if order.get("status") in ("closed", "canceled", "expired", "rejected") \
                            or time.monotonic() >= repost_at:
                        break
                    self.sleep(self.poll_s)
                if order.get("status") == "open":
                    # Price moved away: cancel and re-post at the new best price.
                    order = self._cancel(order["id"], sym)
            except Exception:
                self._cancel(order["id"], sym)  # never leave an order behind (raises if it can't)
                raise
            got = float(order.get("filled") or 0)
            filled += got
            cost += float(order.get("cost") or 0)
            fee += float((order.get("fee") or {}).get("cost") or 0)
            if not got and order.get("status") != "closed":
                self.sleep(self.poll_s)  # post-only refused (price crossed): give the book a moment

        maker_filled = filled  # what the post-only orders got (maker fee)
        if filled < qty:
            book = self.ex.fetch_order_book(sym, limit=5)
            price = book["asks"][0][0] if side == "buy" else book["bids"][0][0]  # what a market order pays
            remaining = rounded(affordable(qty - filled, price, cost + fee, taker))
            if not too_small(remaining, price):
                m = self.ex.create_order(sym, "market", side, remaining, None, {"userref": BOT_USERREF})
                m = self._wait_closed(m["id"], sym)
                filled += float(m.get("filled") or 0)
                cost += float(m.get("cost") or 0)
                fee += float((m.get("fee") or {}).get("cost") or 0)

        if filled <= 0:
            return None
        avg = cost / filled
        to_eur = prices.get(quote, 1.0)  # cost and fee are in the quote currency
        log.info("LIVE %s %.8g %s @ %.8g %s (fee %.6g %s)", side, filled, base, avg, quote, fee, quote)
        return Fill(now.isoformat(), side, base, filled, avg, cost * to_eur, fee * to_eur, reason, quote,
                    maker_share=maker_filled / filled)
