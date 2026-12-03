"""Paper trading vs backtest: same prices, same strategy -> close results."""

import numpy as np
import pandas as pd
import pytest

from bot.compare import compare, comparison_text
from tests.test_live import make_bot, make_prices


def run_paper(tmp_path, closes, cycles):
    bot = make_bot(tmp_path, closes, every=24)
    bot.broker.path = tmp_path / "paper_portfolio.json"  # where the real bot keeps it
    bot.warmup()
    for _ in range(cycles):
        bot.market.advance()
        bot.step()
    return bot


def test_paper_and_backtest_agree_on_the_same_prices(tmp_path):
    rng = np.random.default_rng(1)
    path = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, 48 * 30)))
    closes = make_prices(list(path))
    closes["ETH"] = 5 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, len(path))))
    bot = run_paper(tmp_path, closes, 48 * 12)
    daily = {c: bot.market.closed_bars(c, "1d") for c in bot.cfg.coins}
    start = pd.Timestamp(bot.broker.p.started_at)
    c = compare(bot.cfg, tmp_path, daily, start=pd.Timestamp("2000-01-01", tz="UTC"))
    assert c["paper"]["rebalances"] > 0
    assert abs(c["paper"]["rebalances"] - c["backtest"]["rebalances"]) <= 1
    assert abs(c["gap"]) < 0.02, comparison_text(c)
    assert "Paper trading vs backtest" in comparison_text(c)
    assert start is not None


def test_not_enough_history(tmp_path):
    bot = make_bot(tmp_path, make_prices([100.0] * 480))
    with pytest.raises(ValueError):
        compare(bot.cfg, tmp_path, {}, start=pd.Timestamp("2024-01-01", tz="UTC"))
    assert "Paper vs backtest" in bot.comparison_text()
