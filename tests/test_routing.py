"""Order routing: direct crypto/crypto pairs, intermediaries, cash asset."""

import numpy as np
import pandas as pd
import pytest

from bot.broker import PaperBroker
from bot.config import Config
from bot.routing import best_route, default_leg_cost, plan

COST = default_leg_cost(0.004, 0.001, 0.002)
PAIRS = {("BTC", "EUR"), ("ETH", "EUR"), ("XRP", "EUR"), ("TRX", "EUR"), ("USDC", "EUR"),
         ("ETH", "BTC"), ("XRP", "BTC"), ("TRX", "BTC"),
         ("BTC", "USDC"), ("ETH", "USDC"), ("XRP", "USDC")}


def legs_of(legs):
    return [(leg.src, leg.dst, leg.symbol, leg.side, round(leg.value, 2)) for leg in legs]


def test_direct_pair_is_one_order():
    legs = plan({"ETH": -100, "BTC": 100}, PAIRS, ["BTC", "USDC"], COST)
    assert legs_of(legs) == [("ETH", "BTC", "ETH/BTC", "sell", 100)]


def test_no_direct_pair_goes_through_a_hub_not_eur():
    # XRP -> TRX: no XRP/TRX pair. Through EUR would be cheaper (liquid pairs)
    # but taxable: BTC is used.
    legs = plan({"XRP": -100, "TRX": 100}, PAIRS, ["BTC", "USDC"], COST)
    assert [(leg.src, leg.dst, leg.symbol, leg.side) for leg in legs] == [
        ("XRP", "BTC", "XRP/BTC", "sell"), ("BTC", "TRX", "TRX/BTC", "buy")]
    assert legs[1].value == pytest.approx(100 * (1 - COST(("XRP", "BTC"))))


def test_eur_is_only_a_last_resort():
    pairs = {("XRP", "EUR"), ("TRX", "EUR")}
    assert best_route("XRP", "TRX", pairs, ["BTC"], COST) == [("XRP", "EUR"), ("TRX", "EUR")]
    assert best_route("XRP", "TRX", pairs, ["BTC"], COST, fallback_hub=None) is None


def test_shared_legs_are_merged():
    # Sell XRP to buy ETH and TRX: no XRP/ETH nor XRP/TRX pair, so both go
    # through BTC, and XRP -> BTC is a single order.
    legs = plan({"XRP": -200, "ETH": 120, "TRX": 80}, PAIRS, ["BTC"], COST)
    assert [(leg.src, leg.dst) for leg in legs] == [("XRP", "BTC"), ("BTC", "ETH"), ("BTC", "TRX")]
    assert legs[0].value == pytest.approx(200)
    assert [leg.stage for leg in legs] == [0, 1, 1]


def test_via_cash_reproduces_the_old_behaviour():
    legs = plan({"ETH": -100, "XRP": 100, "EUR": 0}, PAIRS, ["BTC"], COST, via_cash="EUR")
    assert [(leg.src, leg.dst, leg.symbol) for leg in legs] == [("ETH", "EUR", "ETH/EUR"), ("EUR", "XRP", "XRP/EUR")]


def test_small_moves_are_skipped():
    assert plan({"ETH": -3, "BTC": 3}, PAIRS, ["BTC"], COST, min_value=5) == []


def make_broker(tmp_path, cash, swaps=True):
    cfg = Config(coins=["BTC", "ETH", "XRP"], strategy_type="ensemble", routing={"cash": cash, "swaps": swaps})
    broker = PaperBroker(cfg, tmp_path / "paper.json")
    broker.pairs = PAIRS
    return broker


PRICES = {"BTC": 50000.0, "ETH": 2500.0, "XRP": 0.5, "USDC": 0.9}
NOW = pd.Timestamp("2026-12-01", tz="UTC")


def test_paper_swap_never_touches_eur(tmp_path):
    b = make_broker(tmp_path, "USDC")
    fills = b.rebalance(np.array([0.5, 0.0, 0.0]), PRICES, "entry", NOW)
    # EUR -> USDC (non-taxable purchase), then USDC -> BTC; nothing sold for EUR.
    assert all(not (f.side == "sell" and f.quote == "EUR") for f in fills)
    assert b.p.cash == pytest.approx(0)
    assert b.p.qty["BTC"] * PRICES["BTC"] == pytest.approx(500, rel=0.02)
    assert b.p.qty["USDC"] * PRICES["USDC"] == pytest.approx(500, rel=0.02)
    # Trend moves from BTC to ETH: one ETH/BTC order, no EUR, no USDC.
    fills = b.rebalance(np.array([0.0, 0.5, 0.0]), PRICES, "swap", NOW)
    assert [(f.coin, f.quote, f.side) for f in fills] == [("ETH", "BTC", "buy")]
    assert b.p.qty["BTC"] == 0
    assert b.p.qty["ETH"] * PRICES["ETH"] == pytest.approx(500, rel=0.02)
    # Exit everything: goes to USDC.
    b.rebalance(np.zeros(3), PRICES, "exit", NOW)
    assert b.p.qty["ETH"] == 0 and b.p.cash == pytest.approx(0)
    assert b.value(PRICES) == pytest.approx(1000, rel=0.03)


def test_paper_eur_cash_without_swaps_is_unchanged(tmp_path):
    b = make_broker(tmp_path, "EUR", swaps=False)
    b.rebalance(np.array([0.5, 0.0, 0.0]), PRICES, "entry", NOW)
    fills = b.rebalance(np.array([0.0, 0.5, 0.0]), PRICES, "swap", NOW)
    assert [(f.side, f.coin, f.quote) for f in fills] == [("sell", "BTC", "EUR"), ("buy", "ETH", "EUR")]


def test_old_fills_without_quote_still_load(tmp_path):
    b = make_broker(tmp_path, "EUR")
    b.p.fills.append({"time": "t", "side": "buy", "coin": "BTC", "qty": 1, "price": 1, "value": 1,
                      "fee": 0, "reason": "old"})
    b.save()
    from bot.live import _fill_text

    assert "EUR" in _fill_text(b.p.fills[-1])


def test_missing_pair_falls_back_to_eur(tmp_path):
    b = make_broker(tmp_path, "USDC")
    b.pairs = {("BTC", "EUR"), ("ETH", "EUR"), ("XRP", "EUR")}  # Kraken list without USDC nor crypto pairs
    fills = b.rebalance(np.array([0.5, 0.0, 0.0]), PRICES, "entry", NOW)
    assert [(f.side, f.coin, f.quote) for f in fills] == [("buy", "BTC", "EUR")]


def test_unknown_cash_price_uses_eur(tmp_path):
    b = make_broker(tmp_path, "USDC")
    prices = {k: v for k, v in PRICES.items() if k != "USDC"}
    fills = b.rebalance(np.array([0.5, 0.0, 0.0]), prices, "entry", NOW)
    assert [(f.coin, f.quote) for f in fills] == [("BTC", "EUR")]


def test_measured_pair_cost_changes_the_route():
    # By default ETH -> XRP goes through USDC (liquid pairs, lower slippage).
    assert best_route("ETH", "XRP", PAIRS, ["BTC", "USDC"], COST) == [("ETH", "USDC"), ("XRP", "USDC")]
    # Measured: the /BTC pairs are in fact tighter, so BTC wins.
    cost = default_leg_cost(0.004, 0.001, 0.002, per_pair={"ETH/BTC": 0.0002, "XRP/BTC": 0.0002})
    assert best_route("ETH", "XRP", PAIRS, ["BTC", "USDC"], cost) == [("ETH", "BTC"), ("XRP", "BTC")]


def test_coin_leaving_the_basket_does_not_take_the_hub_amount_of_another_swap(tmp_path):
    """BTC leaves the basket (target 0) and is also the hub of XRP -> TRX: the
    BTC received from XRP must go on to TRX, not be sold to cash with BTC."""
    import numpy as np

    from bot.broker import PaperBroker
    from bot.config import Config

    cfg = Config(coins=["BTC", "XRP", "TRX"], routing={"cash": "USDC", "hubs": ["BTC", "USDC"]})
    b = PaperBroker(cfg, tmp_path / "p.json")
    b.pairs = {("BTC", "EUR"), ("XRP", "EUR"), ("TRX", "EUR"), ("USDC", "EUR"), ("BTC", "USDC"),
               ("XRP", "BTC"), ("TRX", "BTC")}
    prices = {"BTC": 50000.0, "XRP": 1.0, "TRX": 0.1, "USDC": 0.9}
    b.p.cash, b.p.qty = 0.0, {"BTC": 0.001, "XRP": 150.0, "TRX": 0.0, "USDC": 0.0}
    b.rebalance(np.array([0.0, 0.0, 0.3]), prices, "test", pd.Timestamp("2026-01-01", tz="UTC"))
    assert 55 < b.p.qty["TRX"] * prices["TRX"] < 65  # 30% of 200 EUR, not every BTC held
    assert b.p.qty["USDC"] * prices["USDC"] > 120  # the rest went to cash
    assert b.p.qty["BTC"] < 1e-9 and b.p.qty["XRP"] < 1e-9
