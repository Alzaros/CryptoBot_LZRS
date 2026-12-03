"""KrakenBroker tests against a fake exchange (no network, no real orders)."""

import numpy as np
import pandas as pd

from bot.config import Config
from bot.kraken_broker import BOT_USERREF, KrakenBroker


class FakeExchange:
    def __init__(self, limit_fills: bool):
        self.limit_fills = limit_fills
        self.orders, self.created = {}, []
        self.balance = {"EUR": 200.0, "BTC": 0.0}

    def load_markets(self):
        return {}

    def market(self, sym):
        return {"limits": {"amount": {"min": 0.0001}}}

    def amount_to_precision(self, sym, qty):
        return f"{qty:.8f}"

    def fetch_balance(self):
        return {"total": dict(self.balance)}

    def fetch_order_book(self, sym, limit=5):
        return {"bids": [[49990.0, 1]], "asks": [[50010.0, 1]]}

    def create_order(self, sym, type_, side, qty, price=None, params=None):
        oid = str(len(self.orders))
        px = price or 50000.0
        done = type_ == "market" or self.limit_fills
        self.orders[oid] = {"id": oid, "status": "closed" if done else "open", "filled": qty if done else 0.0,
                            "cost": qty * px if done else 0.0, "fee": {"cost": qty * px * (0.0025 if type_ == "limit" else 0.004)}}
        self.created.append((type_, side, float(qty), params))
        return self.orders[oid]

    def fetch_order(self, oid, sym):
        return self.orders[oid]

    def cancel_order(self, oid, sym):
        self.orders[oid]["status"] = "canceled"

    def fetch_open_orders(self, sym=None):
        return [o for o in self.orders.values() if o["status"] == "open"]


def make(limit_fills):
    cfg = Config(coins=["BTC"], costs={"limit_order_wait_s": 1})
    ex = FakeExchange(limit_fills)
    return KrakenBroker(cfg, ex, sleep=lambda s: None, poll_s=0), ex


def test_limit_order_filled_as_maker():
    broker, ex = make(limit_fills=True)
    fills = broker.rebalance(np.array([1.0]), {"BTC": 50000.0}, "test", pd.Timestamp.now(tz="UTC"))
    assert [c[0] for c in ex.created] == ["limit"]
    assert ex.created[0][3]["postOnly"] is True and ex.created[0][3]["userref"] == BOT_USERREF
    assert fills[0].side == "buy" and fills[0].price == 49990.0


def test_unfilled_limit_falls_back_to_market():
    broker, ex = make(limit_fills=False)
    fills = broker.rebalance(np.array([1.0]), {"BTC": 50000.0}, "test", pd.Timestamp.now(tz="UTC"))
    assert [c[0] for c in ex.created] == ["limit", "market"]
    assert fills and fills[0].qty > 0


def test_order_below_minimum_is_skipped():
    broker, ex = make(limit_fills=True)
    ex.balance = {"EUR": 1.0, "BTC": 0.0}  # 1 EUR buys less than the 0.0001 BTC minimum
    assert broker.rebalance(np.array([1.0]), {"BTC": 50000.0}, "test", pd.Timestamp.now(tz="UTC")) == []
    assert ex.created == []


def test_unfilled_limit_is_reposted_before_market(monkeypatch):
    """The first limit order is not filled: it is cancelled and re-posted at the
    new best price; the second one fills, so no market order is needed."""
    clock = iter(range(10_000))
    monkeypatch.setattr("bot.kraken_broker.time.monotonic", lambda: next(clock))
    cfg = Config(coins=["BTC"], costs={"limit_order_wait_s": 20, "limit_reprice_s": 5})
    ex = FakeExchange(limit_fills=False)
    real_create = ex.create_order

    def create(sym, type_, side, qty, price=None, params=None):
        ex.limit_fills = len(ex.created) >= 1  # only the re-posted order fills
        return real_create(sym, type_, side, qty, price, params)

    ex.create_order = create
    broker = KrakenBroker(cfg, ex, sleep=lambda s: None, poll_s=0)
    fills = broker.rebalance(np.array([1.0]), {"BTC": 50000.0}, "test", pd.Timestamp.now(tz="UTC"))
    assert [c[0] for c in ex.created] == ["limit", "limit"]
    assert fills and fills[0].qty > 0


def test_crypto_to_crypto_uses_the_direct_pair():
    class CrossExchange(FakeExchange):
        def load_markets(self):
            return {s: {"base": s.split("/")[0], "quote": s.split("/")[1]}
                    for s in ["BTC/EUR", "ETH/EUR", "ETH/BTC"]}

        def fetch_order_book(self, sym, limit=5):
            if sym == "ETH/BTC":
                return {"bids": [[0.04999, 1]], "asks": [[0.05001, 1]]}
            return super().fetch_order_book(sym, limit)

        def create_order(self, sym, type_, side, qty, price=None, params=None):
            self.symbols = getattr(self, "symbols", []) + [sym]
            return super().create_order(sym, type_, side, qty, price, params)

    cfg = Config(coins=["BTC", "ETH"], costs={"limit_order_wait_s": 1})
    ex = CrossExchange(limit_fills=True)
    ex.balance = {"EUR": 0.0, "BTC": 0.004, "ETH": 0.0}
    broker = KrakenBroker(cfg, ex, sleep=lambda s: None, poll_s=0)
    prices = {"BTC": 50000.0, "ETH": 2500.0}
    fills = broker.rebalance(np.array([0.0, 1.0]), prices, "test", pd.Timestamp.now(tz="UTC"))
    assert ex.symbols == ["ETH/BTC"]  # one swap, no sale to EUR
    assert fills[0].side == "buy" and fills[0].coin == "ETH" and fills[0].quote == "BTC"


def test_live_bookkeeping_survives_restart(tmp_path):
    cfg = Config(coins=["BTC"], costs={"limit_order_wait_s": 1})
    ex = FakeExchange(limit_fills=True)
    broker = KrakenBroker(cfg, ex, tmp_path / "live.json", sleep=lambda s: None, poll_s=0)
    assert broker.value({"BTC": 50000.0}) == 200.0
    assert broker.p.start_value == broker.p.peak == 200.0  # set at the first valuation
    now = pd.Timestamp.now(tz="UTC")
    ex.balance = {"EUR": 200.0, "BTC": 0.0}
    broker.rebalance(np.array([1.0]), {"BTC": 50000.0}, "test", now)
    again = KrakenBroker(cfg, ex, tmp_path / "live.json")
    assert again.p.start_value == 200.0 and again.p.last_trade_time == now.isoformat()
    assert len(again.p.fills) == 1 and again.hours_since_trade(now) == 0


def test_live_mode_and_separate_state(monkeypatch):
    from bot.live import get_mode, state_dir_for

    monkeypatch.setenv("MODE", "live")
    assert get_mode() == "live" and str(state_dir_for("live")) == "state/live"
    monkeypatch.delenv("MODE")
    assert get_mode() == "paper" and str(state_dir_for("paper")) == "state"


def _now():
    return pd.Timestamp.now(tz="UTC")


def test_buy_with_whole_balance_leaves_room_for_the_taker_fee():
    """Spending all the EUR: limit and market orders must both fit in the
    balance, fees included (Kraken would answer "insufficient funds")."""
    broker, ex = make(limit_fills=False)  # limit never fills -> market order at the ask
    broker.rebalance(np.array([1.0]), {"BTC": 49000.0}, "test", _now())  # price rose since the bar close
    market = [c for c in ex.created if c[0] == "market"][0]
    assert market[2] * 50010.0 * (1 + 0.008) <= 200.0


def test_failed_leg_does_not_stop_the_others_and_is_reported():
    class Flaky(FakeExchange):
        def load_markets(self):
            return {s: {"base": s.split("/")[0], "quote": s.split("/")[1]} for s in ["BTC/EUR", "ETH/EUR"]}

        def create_order(self, sym, type_, side, qty, price=None, params=None):
            if sym == "BTC/EUR":
                raise RuntimeError("EOrder:Insufficient funds")
            return super().create_order(sym, type_, side, qty, price, params)

    cfg = Config(coins=["BTC", "ETH"], costs={"limit_order_wait_s": 1}, routing={"cash": "EUR"})
    ex = Flaky(limit_fills=True)
    ex.balance = {"EUR": 200.0}
    broker = KrakenBroker(cfg, ex, sleep=lambda s: None, poll_s=0)
    fills = broker.rebalance(np.array([0.5, 0.5]), {"BTC": 50000.0, "ETH": 50000.0}, "test", _now())
    assert len(fills) == 1 and fills[0].coin == "ETH"
    assert len(broker.last_errors) == 1 and "BTC/EUR" in broker.last_errors[0]


def test_cancel_race_with_a_fill_is_not_an_error():
    """The order fills just before the cancel: Kraken refuses the cancel, the
    fill must still be counted and no market order sent."""
    broker, ex = make(limit_fills=False)

    def cancel(oid, sym):
        o = ex.orders[oid]
        o.update(status="closed", filled=ex.created[-1][2], cost=ex.created[-1][2] * 49990.0)
        raise RuntimeError("EOrder:Unknown order")

    ex.cancel_order = cancel
    fills = broker.rebalance(np.array([1.0]), {"BTC": 50000.0}, "test", _now())
    assert [c[0] for c in ex.created] == ["limit"] and fills and not broker.last_errors


def test_bot_orders_left_open_are_cancelled_but_not_manual_ones():
    broker, ex = make(limit_fills=True)
    ex.orders = {"a": {"id": "a", "status": "open", "info": {"userref": BOT_USERREF}, "symbol": "BTC/EUR"},
                 "b": {"id": "b", "status": "open", "info": {"userref": 0}, "symbol": "BTC/EUR"}}
    assert broker.cancel_bot_orders() == 1
    assert ex.orders["a"]["status"] == "canceled" and ex.orders["b"]["status"] == "open"


def test_sale_to_eur_refused_when_cash_is_usdc_except_for_safety_exits():
    cfg = Config(coins=["BTC"], costs={"limit_order_wait_s": 1}, routing={"cash": "USDC", "hubs": ["BTC", "USDC"]})
    ex = FakeExchange(limit_fills=True)  # no market list: only EUR pairs are known
    ex.balance = {"EUR": 0.0, "BTC": 0.004}
    broker = KrakenBroker(cfg, ex, sleep=lambda s: None, poll_s=0)
    prices = {"BTC": 50000.0, "USDC": 0.9}
    assert broker.rebalance(np.array([0.0]), prices, "trend: BTC 0%", _now()) == []
    assert ex.created == [] and "taxable" in broker.last_errors[0]
    assert broker.rebalance(np.array([0.0]), prices, "guard: -31% below peak", _now())


def test_maker_share_is_recorded_and_reported():
    from bot.broker import execution_stats

    broker, _ = make(limit_fills=True)
    maker = broker.rebalance(np.array([1.0]), {"BTC": 50000.0}, "test", pd.Timestamp.now(tz="UTC"))
    assert maker[0].maker_share == 1.0
    broker, _ = make(limit_fills=False)
    market = broker.rebalance(np.array([1.0]), {"BTC": 50000.0}, "test", pd.Timestamp.now(tz="UTC"))
    assert market[0].maker_share == 0.0
    from dataclasses import asdict

    st = execution_stats([asdict(maker[0]), asdict(market[0]), {"value": 10, "fee": 0.04, "time": "2026-01-01"}])
    assert st["orders"] == 2 and st["to_market"] == 1  # the simulated fill (no maker_share) is ignored
    assert 0.4 < st["maker_share"] < 0.6 and st["fee_rate"] > 0
    assert execution_stats([{"value": 10, "fee": 0.04, "time": "2026-01-01"}]) is None
