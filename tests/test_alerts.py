"""Stale-price and USDC de-peg alerts."""

import numpy as np
import pandas as pd

from bot import alerts
from tests.test_live import make_bot, make_prices


def collect(bot):
    sent = []
    bot.notify.send = lambda text, **k: sent.append(text)
    return sent


def test_stale_prices_alert_once_then_recover(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    sent = collect(bot)
    bot.warmup()
    last_close = bot.last_bar + pd.Timedelta(minutes=30)
    bot.step(now=last_close + pd.Timedelta(minutes=40))  # no new bar yet: normal
    assert sent == []
    bot.step(now=last_close + pd.Timedelta(minutes=120))
    bot.step(now=last_close + pd.Timedelta(minutes=150))
    assert len(sent) == 1 and "No new prices" in sent[0]
    assert (tmp_path / "heartbeat").exists()  # alive: the watchdog must not say "not responding"
    bot.market.advance()
    bot.step(now=last_close + pd.Timedelta(minutes=31))
    assert any("updating again" in m for m in sent)


def test_frozen_price_detected():
    recent = [{"BTC": 100.0 + i, "TRX": 0.25} for i in range(alerts.FROZEN_BARS)]
    msg = alerts.stale_problem(None, pd.Timestamp.now(tz="UTC"), recent)
    assert msg and "TRX" in msg and "BTC" not in msg
    assert alerts.stale_problem(None, pd.Timestamp.now(tz="UTC"), recent[1:]) is None


def test_usdc_depeg_alert(tmp_path):
    bot = make_bot(tmp_path, make_prices(list(np.linspace(100, 110, 480))))
    bot.cfg.routing.cash = "USDC"
    sent = collect(bot)
    bot.market.price = lambda a: 0.92
    bot.market.usd_price = lambda a: 0.97
    bot.warmup()
    bot.market.advance()
    bot.step()
    assert len(sent) >= 1 and any("USDC is worth 0.9700" in m for m in sent)
    bot.market.usd_price = lambda a: 0.999
    bot.market.advance()
    bot.step()
    assert any("back above" in m for m in sent)
    assert alerts.usdc_problem(0.985) is None and alerts.usdc_problem(None) is None
