"""Config freeze: a settings change restarts the observation, cosmetic ones don't."""

import datetime

import pandas as pd

from bot.config import Config
from bot.freeze import Freeze, fingerprint
from bot.live import reset_paper


def cfg(**kw):
    return Config(coins=["BTC", "ETH"], strategy_type="ensemble", **kw)


def test_fingerprint_ignores_language_and_freeze_date():
    assert fingerprint(cfg()) == fingerprint(cfg(language="fr", frozen_since=datetime.date(2026, 12, 3)))
    assert fingerprint(cfg()) != fingerprint(cfg(ensemble={"rebalance_threshold": 0.2}))
    assert fingerprint(cfg()) != fingerprint(Config(coins=["BTC", "ETH", "SOL"], strategy_type="ensemble"))


def test_first_run_uses_declared_date_then_detects_a_change(tmp_path):
    now = pd.Timestamp("2026-12-10", tz="UTC")
    since, changed = Freeze(cfg(frozen_since=datetime.date(2026, 12, 3)), tmp_path).check(now)
    assert since == pd.Timestamp("2026-12-03", tz="UTC") and not changed
    assert Freeze(cfg(language="fr"), tmp_path).check(now) == (since, False)  # cosmetic: still frozen
    later = pd.Timestamp("2026-12-20", tz="UTC")
    since2, changed = Freeze(cfg(risk={"max_drawdown": 0.25}), tmp_path).check(later)
    assert changed and since2 == later
    f = Freeze(cfg(risk={"max_drawdown": 0.25}), tmp_path)
    assert f.since() == later and len(f.read()["history"]) == 1


def test_reset_paper_archives_the_run_and_keeps_prices(tmp_path):
    for name in ("paper_portfolio.json", "equity.csv", "prices.csv", "language.json", "freeze.json"):
        (tmp_path / name).write_text("x")
    dest = reset_paper(tmp_path, pd.Timestamp("2026-12-03 08:00", tz="UTC"))
    assert (dest / "paper_portfolio.json").exists() and (dest / "equity.csv").exists()
    assert not (tmp_path / "paper_portfolio.json").exists() and not (tmp_path / "freeze.json").exists()
    assert (tmp_path / "prices.csv").exists() and (tmp_path / "language.json").exists()
