import numpy as np

from bot.broker import default_pairs
from bot.config import load_config
from bot.routing import default_leg_cost
from scripts.preflight import describe_plan, needed_pairs


def test_needed_pairs_cover_coins_and_cash():
    cfg = load_config("config.yaml")
    pairs = needed_pairs(cfg)
    assert "BTC/EUR" in pairs and "USDC/EUR" in pairs
    assert len(pairs) == len(set(pairs))


def test_existing_eur_goes_to_usdc_without_taxable_sale():
    cfg = load_config("config.yaml")
    cfg.coins = ["BTC", "ETH"]
    prices = {"BTC": 80000.0, "ETH": 3000.0, "USDC": 0.9, "EUR": 1.0}
    held = {"BTC": 500.0, "ETH": 300.0, "EUR": 200.0}
    pairs = default_pairs(cfg) | {("ETH", "BTC"), ("BTC", "USDC"), ("ETH", "USDC"), ("USDC", "EUR")}
    lines, fees, to_eur = describe_plan(cfg, np.array([0.5, 0.2]), held, prices, pairs,
                                        default_leg_cost(cfg.costs.fee_rate, cfg.costs.slippage, cfg.costs.slippage))
    assert to_eur == 0.0                      # nothing sold to EUR
    assert any("EUR -> USDC" in l for l in lines)  # leftover EUR swept to the cash asset
    assert fees > 0
