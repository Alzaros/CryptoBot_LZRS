"""Order ledger and tax export."""

import json

import numpy as np
import pandas as pd

from bot.ledger import Ledger, row
from scripts.export_tax_csv import collect
from tests.test_live import make_bot, make_prices


def test_row_marks_sales_to_eur_as_taxable():
    sell_eur = {"time": "2026-12-03T00:00:00+00:00", "side": "sell", "coin": "BTC", "qty": 0.001, "price": 80000.0,
                "value": 80.0, "fee": 0.32, "reason": "trend", "quote": "EUR"}
    swap = {**sell_eur, "coin": "ETH", "quote": "BTC", "qty": 0.03, "price": 0.033}
    to_usdc = {**sell_eur, "quote": "USDC", "price": 92000.0}
    assert row(sell_eur, "live", 185.0)["taxable_sale_to_eur"] == "yes"
    assert row(swap, "live", 185.0)["taxable_sale_to_eur"] == "no"
    assert row(to_usdc, "live", 185.0)["taxable_sale_to_eur"] == "no"
    r = row(swap, "live", 185.0)
    assert r["pair"] == "ETH/BTC" and abs(float(r["base_price_eur"]) - 80.0 / 0.03) < 1e-3 and r["portfolio_value_eur"] == "185.00"


def test_bot_writes_every_order_to_the_ledger_and_export_merges_old_ones(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    bot.warmup()
    bot.market.advance()
    fills = bot.step()
    assert fills
    rows = Ledger(tmp_path / "fills.csv", "paper").read()
    assert len(rows) == len(fills) and rows[0]["portfolio_value_eur"] == "1000.00"
    # An older order only known by the portfolio file is added to the export.
    data = json.loads((tmp_path / "paper.json").read_text())
    data["fills"].insert(0, {**data["fills"][0], "time": "2026-01-01T00:00:00+00:00"})
    (tmp_path / "paper_portfolio.json").write_text(json.dumps(data))
    out = collect(tmp_path, "paper")
    assert len(out) == len(fills) + 1 and out[0]["time_utc"].startswith("2026-01-01")
