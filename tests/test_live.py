"""Live (paper) bot tests with a fake market. No network, no Telegram."""

import numpy as np
import pandas as pd
import pytest

from bot.broker import PaperBroker
from bot.config import Config
from bot.live import Bot, Control, load_env
from bot.notifier import Notifier

COINS = ["BTC", "ETH"]


class FakeMarket:
    """Serves 30-minute bars up to a movable 'now'."""

    def __init__(self, closes: pd.DataFrame):
        self.all = closes
        self.now_idx = len(closes) // 2

    def closed_bars(self, coin, timeframe, limit=720):
        s = self.all[coin].iloc[: self.now_idx]
        if timeframe == "1d":
            s = s.resample("1D").last()
            s = s.iloc[:-1]  # today's daily bar is not closed yet
        df = pd.DataFrame({"close": s})
        return df.iloc[-limit:]

    def min_amount(self, coin):
        return 0.0

    def advance(self, n=1):
        self.now_idx += n


def make_prices(path):
    idx = pd.date_range("2024-01-01", periods=len(path), freq="30min", tz="UTC")
    return pd.DataFrame({"BTC": path, "ETH": np.array(path) * 0.05}, index=idx)


def make_bot(tmp_path, closes, every=0.5, **risk):
    cfg = Config(coins=COINS, strategy_type="ensemble",
                 ensemble={"horizons_days": [1, 2], "decision_every_hours": every, "rebalance_threshold": 0.1},
                 risk=risk or {"max_drawdown": 0.3})
    broker = PaperBroker(cfg, tmp_path / "paper.json")
    bot = Bot(cfg, FakeMarket(closes), broker, Notifier(token="", chat_id=""), state_dir=tmp_path)
    return bot


def test_warmup_then_buys_in_uptrend(tmp_path):
    path = [100 * 1.001 ** i for i in range(48 * 10)]  # steady uptrend over 10 days
    bot = make_bot(tmp_path, make_prices(path))
    bot.warmup()
    assert bot.strategy.ready
    bot.market.advance()
    fills = bot.step()
    assert fills and all(f.side == "buy" for f in fills)
    assert bot.broker.p.cash < 200


def test_no_new_bar_means_no_action(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    bot.warmup()
    assert bot.step() == []  # nothing new since warmup


def test_pause_to_eur_sells_everything_and_resume(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    bot.warmup()
    bot.market.advance()
    bot.step()
    assert sum(bot.broker.p.qty.values()) > 0
    bot.control.write(paused=True, to_eur=True, reason="manual")
    bot.market.advance()
    bot.step()
    assert all(q == 0 for q in bot.broker.p.qty.values())
    bot.market.advance()
    assert bot.step() == []  # paused: no trading
    bot.control.write(paused=False)
    bot.market.advance()
    assert bot.step()  # trading again


def test_drawdown_guard_sells_and_pauses(tmp_path):
    up = [100 * 1.001 ** i for i in range(300)]
    crash = [up[-1] * 0.5] * 180
    bot = make_bot(tmp_path, make_prices(up + crash), max_drawdown=0.2)
    bot.market.now_idx = 290
    bot.warmup()
    bot.market.advance()
    bot.step()
    assert sum(bot.broker.p.qty.values()) > 0
    bot.market.now_idx = 305  # into the crash
    bot.step()
    assert all(q == 0 for q in bot.broker.p.qty.values())
    assert bot.control.read()["reason"] == "drawdown guard"


def test_portfolio_survives_restart(tmp_path):
    closes = make_prices([100 * 1.001 ** i for i in range(480)])
    bot = make_bot(tmp_path, closes)
    bot.warmup()
    bot.market.advance()
    bot.step()
    qty = dict(bot.broker.p.qty)
    bot2 = make_bot(tmp_path, closes)
    assert bot2.broker.p.qty == pytest.approx(qty)


def test_load_env_does_not_override_existing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("FOO_TEST=from_file\nBAR_TEST='quoted'  # comment\n# ignored\n")
    monkeypatch.setenv("FOO_TEST", "from_env")
    monkeypatch.delenv("BAR_TEST", raising=False)
    load_env(str(env))
    import os
    assert os.environ["FOO_TEST"] == "from_env"
    assert os.environ["BAR_TEST"] == "quoted"


def test_notifier_without_token_does_not_send():
    assert Notifier(token="", chat_id="").send("hello") is False


# --- Telegram commands, reports ---------------------------------------------
from bot.notifier import TelegramCommands


class RecordingNotifier(Notifier):
    def __init__(self):
        super().__init__(token="t", chat_id="42")
        self.sent = []

    def send(self, text, buttons=None):
        self.sent.append((text, buttons))
        return True


def _update(chat_id, text):
    return {"update_id": 1, "message": {"chat": {"id": chat_id}, "text": text}}


def test_telegram_commands_only_from_owner(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    n = RecordingNotifier()
    cmds = TelegramCommands(n, bot.telegram_handlers())
    assert cmds.handle_update(_update(999, "/pause")) is None  # stranger: ignored
    assert not bot.control.read().get("paused")
    assert "Paused" in cmds.handle_update(_update(42, "/pause_eur"))
    assert bot.control.read() == {"paused": True, "to_eur": True, "reason": "manual (telegram)"}
    assert "Resumed" in cmds.handle_update(_update(42, "/resume"))
    assert "Commands" in cmds.handle_update(_update(42, "/whatever"))


def _press(chat_id, data):
    return {"update_id": 2, "callback_query": {"id": "cb1", "data": data, "message": {"chat": {"id": chat_id}}}}


def test_telegram_menu_buttons_and_confirmation(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    n = RecordingNotifier()
    n.token = ""  # no network calls for answerCallbackQuery
    cmds = TelegramCommands(n, bot.telegram_handlers())
    assert cmds.handle_update(_update(42, "/start")) == "menu"
    assert n.sent[-1][1] == TelegramCommands._buttons(TelegramCommands.MENU)
    # Pause needs a confirmation: nothing changes on the first press.
    assert cmds.handle_update(_press(42, "ask:/pause_eur")) == "confirm"
    assert not bot.control.read().get("paused")
    assert "Paused" in cmds.handle_update(_press(42, "do:/pause_eur"))
    assert bot.control.read()["to_eur"] is True
    # A stranger's button press is ignored.
    assert cmds.handle_update(_press(999, "do:/resume")) is None
    assert bot.control.read()["paused"] is True


def test_lang_switches_telegram_messages(tmp_path):
    from bot import i18n

    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    n = RecordingNotifier()
    n.token = ""
    cmds = TelegramCommands(n, bot.telegram_handlers())
    try:
        assert cmds.handle_update(_update(42, "/lang")) == "lang"
        assert "Français" in str(n.sent[-1][1])
        assert "français" in cmds.handle_update(_press(42, "do:/lang_fr"))
        assert "En pause" in cmds.handle_update(_update(42, "/pause"))
        cmds.handle_update(_update(42, "/menu"))
        assert n.sent[-1][0] == "Que veux-tu faire ?"
        # Saved: a restarted bot speaks French too.
        i18n.set_language("en")
        make_bot(tmp_path, make_prices([100.0] * 10))
        assert i18n.current() == "fr"
        assert "English" in cmds.handle_update(_press(42, "do:/lang_en"))
        assert "Resumed" in cmds.handle_update(_update(42, "/resume"))
    finally:
        i18n.set_language("en")


def test_weekly_report_and_history(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    bot.warmup()
    for _ in range(20):
        bot.market.advance()
        bot.step()
    h = bot.history.load()
    assert len(h) == 20 and h["btc"].notna().all()
    report = bot.weekly_report(h.index[-1])
    assert "📈 Performance" in report and "· BTC" in report and "bot" in report
    assert "🪙 Coins over 7 days\nBTC" in report
    prices = bot.price_history.load()
    assert len(prices) == 20 and set(prices.columns) == set(bot.cfg.coins)
    assert bot.heartbeat.exists()


def test_chart_with_several_coins():
    from bot.charts import equity_chart_png

    idx = pd.date_range("2026-01-01", periods=50, freq="30min", tz="UTC")
    history = pd.DataFrame({"value": [200 + i for i in range(50)], "btc": [50000 + 10 * i for i in range(50)]}, index=idx)
    prices = pd.DataFrame({c: [p * (1 + 0.001 * i) for i in range(50)]
                           for c, p in {"BTC": 50000, "ETH": 3000, "SOL": 150, "XRP": 2, "TRX": 0.25}.items()}, index=idx)
    prices.iloc[:10, -1] = float("nan")  # a coin added later than the others
    png = equity_chart_png(history, prices=prices)
    assert png[:4] == b"\x89PNG"


# --- Watchdog, chart and orders ---------------------------------------------
from bot import watchdog


def test_watchdog_alerts_once_and_recovers(tmp_path):
    n = RecordingNotifier()
    now = pd.Timestamp("2026-01-01 12:00", tz="UTC")
    assert watchdog.check(tmp_path, n, now=now) == "no_heartbeat"
    (tmp_path / "heartbeat").write_text((now - pd.Timedelta(minutes=10)).isoformat())
    assert watchdog.check(tmp_path, n, now=now) == "ok"
    later = now + pd.Timedelta(hours=2)
    assert watchdog.check(tmp_path, n, now=later) == "alert"
    assert watchdog.check(tmp_path, n, now=later) == "still_down"
    (tmp_path / "heartbeat").write_text(later.isoformat())
    assert watchdog.check(tmp_path, n, now=later) == "recovered"
    assert len(n.sent) == 2


def test_watchdog_alerts_on_missed_decision(tmp_path):
    n = RecordingNotifier()
    now = pd.Timestamp("2026-01-02 03:00", tz="UTC")
    assert watchdog.check_decision(tmp_path, n, 24, now=now) == "no_decision"
    (tmp_path / "last_decision").write_text("2026-01-02 00:00+00:00")
    assert watchdog.check_decision(tmp_path, n, 24, now=now) == "ok"
    late = pd.Timestamp("2026-01-03 03:00", tz="UTC")  # 27 h later: the 01/03 decision was missed
    assert watchdog.check_decision(tmp_path, n, 24, now=late) == "alert"
    assert "missed its strategy decision" in n.sent[-1][0]
    assert watchdog.check_decision(tmp_path, n, 24, now=late) == "still_down"
    (tmp_path / "control.json").write_text('{"paused": true}')
    assert watchdog.check_decision(tmp_path, n, 24, now=late) == "paused"
    (tmp_path / "control.json").write_text('{"paused": false}')
    (tmp_path / "last_decision").write_text("2026-01-03 00:00+00:00")
    assert watchdog.check_decision(tmp_path, n, 24, now=late) == "recovered"
    assert len(n.sent) == 2


def test_chart_and_orders_commands(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    n = RecordingNotifier()
    photos = []
    n.send_photo = lambda png, caption="": photos.append(png) or True
    bot.notify = n
    assert "Not enough history" in bot.send_chart()
    bot.warmup()
    for _ in range(5):
        bot.market.advance()
        bot.step()
    cmds = TelegramCommands(n, bot.telegram_handlers())
    assert cmds.handle_update(_update(42, "/chart")) is None
    assert photos and photos[0][:8] == b"\x89PNG\r\n\x1a\n"
    assert "Last" in cmds.handle_update(_update(42, "/orders"))


def test_emergency_exit_sells_crashing_coin_and_blocks_it(tmp_path):
    up = [100 * 1.001 ** i for i in range(48 * 10)]
    crash = [up[-1] * (1 - 0.03 * k) for k in range(1, 11)]  # -30% in 5 hours
    closes = make_prices(up + crash + [crash[-1]] * 20)
    closes["ETH"] = np.array(up + [up[-1]] * 30) * 0.05  # ETH stays calm
    bot = make_bot(tmp_path, closes, max_drawdown=0.9, emergency_drop=0.2, emergency_cooldown_hours=72)
    bot.market.now_idx = len(up)
    bot.warmup()
    bot.market.advance()
    bot.step()
    assert bot.broker.p.qty.get("BTC", 0) > 0
    bot.cfg.ensemble.decision_every_hours = 24  # the daily decision can't sell; only the emergency exit
    bot.strategy.s.cfg = bot.cfg
    sold = []
    for _ in range(25):
        bot.market.advance()
        sold += [f for f in bot.step() if f.side == "sell"]
    assert sold and all(f.coin == "BTC" for f in sold)  # ETH untouched
    assert "emergency" in bot.broker.p.fills[-1]["reason"]
    assert bot.broker.p.qty.get("BTC", 0) == 0  # not bought back during the cooldown
    assert bot.broker.p.qty.get("ETH", 0) > 0
    # The block survives a restart.
    bot2 = make_bot(tmp_path, closes, max_drawdown=0.9, emergency_drop=0.2)
    assert "BTC" in bot2.emergency.blocked_until


def test_decision_bar_not_missed_when_two_bars_arrive_at_once(tmp_path):
    path = [100 * 1.001 ** i for i in range(48 * 10)]
    bot = make_bot(tmp_path, make_prices(path), every=24)
    bot.market.now_idx = 48 * 5 - 1  # last closed bar opens at 23:00
    bot.warmup()
    assert bot.strategy.ready
    bot.market.advance(2)  # 23:30 (the daily decision bar) and 00:00 arrive together
    fills = bot.step()
    assert fills and all(f.side == "buy" for f in fills)
    assert "Last decision" in bot.status_text() and "Next decision" in bot.status_text()
    assert (tmp_path / "last_decision").exists()  # read by the watchdog


def test_unpriced_dust_is_ignored_not_fatal(tmp_path):
    closes = make_prices(np.linspace(100, 200, 400))
    bot = make_bot(tmp_path, closes)
    bot.warmup()
    bot.broker.p.qty["ETH.F"] = 0.1  # staked balance, no EUR price on Kraken

    def price(a):
        raise ValueError(a)

    bot.market.price = price
    bot.prices = {"BTC": 200.0, "ETH": 10.0}
    bot._update_extra_prices()  # must not raise
    assert "ETH.F" in bot._unpriced


def test_bot_runs_on_the_real_broker(tmp_path):
    from bot.kraken_broker import KrakenBroker
    from tests.test_kraken_broker import FakeExchange

    closes = make_prices(np.linspace(100, 200, 400))
    cfg = Config(coins=COINS, strategy_type="ensemble",
                 ensemble={"horizons_days": [1, 2], "decision_every_hours": 0.5, "rebalance_threshold": 0.1},
                 costs={"limit_order_wait_s": 1})
    ex = FakeExchange(limit_fills=True)
    broker = KrakenBroker(cfg, ex, tmp_path / "live.json", sleep=lambda s: None, poll_s=0, balance_ttl_s=0)
    bot = Bot(cfg, FakeMarket(closes), broker, Notifier(token="", chat_id=""), state_dir=tmp_path)
    bot.warmup()
    for _ in range(3):
        bot.market.advance()
        bot.step()
    assert ex.created and all(c[0] == "limit" and c[3]["postOnly"] for c in ex.created)  # maker orders only
    assert "[LIVE]" in bot.status_text()
    assert broker.p.peak > 0 and (tmp_path / "live.json").exists()


def test_decision_retried_when_the_cycle_fails_after_reading_bars(tmp_path):
    """The bars of a decision were read, then the cycle failed (e.g. no price for
    USDC): the decision must be made at the next cycle, not a day later."""
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(48 * 10)]), every=24)
    bot.warmup()
    assert bot.strategy.ready
    while True:  # step up to the bar just before midnight UTC
        nxt = bot.market.all.index[bot.market.now_idx] + pd.Timedelta(minutes=30)
        if nxt.hour == 0 and nxt.minute == 0:
            break
        bot.market.advance()
        bot.step()
    bot.last_decision = None
    real = bot._update_extra_prices

    def fail():
        raise RuntimeError("network")

    bot._update_extra_prices = fail
    bot.market.advance()
    with pytest.raises(RuntimeError):
        bot.step()  # the midnight bar is read, then the cycle fails
    assert bot.last_decision is None
    bot._update_extra_prices = real
    bot.market.advance()
    bot.step()  # 00:30 is not a decision bar, but the missed decision is made now
    assert bot.last_decision is not None


def test_failed_orders_are_retried_then_given_up(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(48 * 10)]))
    bot.warmup()
    calls = []

    def failing(*a, **k):
        calls.append(1)
        bot.broker.last_errors = ["buy BTC/EUR: EOrder:Insufficient funds"]
        return []

    bot.broker.rebalance = failing
    bot.strategy.s.is_decision_bar = False
    bot._pending_decision = True
    bot.strategy.s.on_bar_orig = bot.strategy.s.on_bar
    bot.strategy.s.on_bar = lambda *a, **k: (bot.strategy.s.on_bar_orig(*a, **k),
                                             setattr(bot.strategy.s, "is_decision_bar", False))
    for _ in range(Bot.MAX_RETRIES + 3):
        bot.market.advance()
        bot.step()
    assert len(calls) == Bot.MAX_RETRIES + 1  # first try + retries, then given up


def test_emergency_exit_sells_to_usdc_not_eur(tmp_path):
    """With USDC as cash, the emergency exit must not sell to EUR (taxable in France)."""
    up = [100 * 1.001 ** i for i in range(48 * 10)]
    crash = [up[-1] * (1 - 0.03 * k) for k in range(1, 11)]
    closes = make_prices(up + crash + [crash[-1]] * 20)
    closes["ETH"] = np.array(up + [up[-1]] * 30) * 0.05
    cfg = Config(coins=COINS, strategy_type="ensemble",
                 ensemble={"horizons_days": [1, 2], "decision_every_hours": 0.5, "rebalance_threshold": 0.1},
                 risk={"max_drawdown": 0.9, "emergency_drop": 0.2}, routing={"cash": "USDC", "hubs": ["BTC", "USDC"]})
    market = FakeMarket(closes)
    market.price = lambda a: 0.92  # USDC in EUR
    market.pairs = lambda: {("BTC", "EUR"), ("ETH", "EUR"), ("USDC", "EUR"), ("BTC", "USDC"), ("ETH", "USDC"),
                            ("ETH", "BTC")}
    bot = Bot(cfg, market, PaperBroker(cfg, tmp_path / "paper.json"), Notifier(token="", chat_id=""),
              state_dir=tmp_path)
    market.now_idx = len(up)
    bot.warmup()
    market.advance()
    bot.step()
    assert bot.broker.p.qty.get("BTC", 0) > 0
    bot.cfg.ensemble.decision_every_hours = 24
    bot.strategy.s.cfg = bot.cfg
    sold = []
    for _ in range(25):
        market.advance()
        sold += [f for f in bot.step() if f.side == "sell" and "emergency" in f.reason]
    assert sold and all(f.coin == "BTC" and f.quote == "USDC" for f in sold)


def test_reconciliation_pauses_on_a_deposit_and_resume_accepts_it(tmp_path):
    from bot.kraken_broker import KrakenBroker
    from tests.test_kraken_broker import FakeExchange

    closes = make_prices(np.linspace(100, 200, 400))
    cfg = Config(coins=COINS, strategy_type="ensemble",
                 ensemble={"horizons_days": [1, 2], "decision_every_hours": 0.5, "rebalance_threshold": 0.1},
                 costs={"limit_order_wait_s": 1})
    ex = FakeExchange(limit_fills=True)
    broker = KrakenBroker(cfg, ex, tmp_path / "live.json", sleep=lambda s: None, poll_s=0, balance_ttl_s=0)
    sent = []
    notifier = Notifier(token="", chat_id="")
    notifier.send = lambda text, **k: sent.append(text)
    bot = Bot(cfg, FakeMarket(closes), broker, notifier, state_dir=tmp_path)
    bot.warmup()
    for _ in range(3):  # the bot's own orders are never a mismatch
        bot.market.advance()
        bot.step()
    assert not bot.control.read().get("paused")
    start = broker.p.start_value
    ex.balance["EUR"] = ex.balance.get("EUR", 0) + 100  # deposit made on Kraken
    bot.market.advance()
    bot.step()
    ctl = bot.control.read()
    assert ctl["paused"] and ctl["reason"] == "balance mismatch"
    assert any("EUR: +100" in m for m in sent)
    n_alerts = len(sent)
    bot.market.advance()
    bot.step()
    assert len(sent) == n_alerts  # one alert per incident
    bot.control.resume()
    bot.market.advance()
    bot.step()
    assert not bot.control.read().get("paused")
    assert abs(broker.p.start_value - (start + 100)) < 1e-6  # the deposit is not counted as a gain
    bot.market.advance()
    bot.step()
    assert not bot.control.read().get("paused")


def test_no_reconciliation_in_paper_mode(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    bot.warmup()
    bot.market.advance()
    bot.step()
    assert not (tmp_path / "reconcile.json").exists()


def test_weekly_report_on_monday_9am_paris_time(tmp_path):
    bot = make_bot(tmp_path, make_prices([100 * 1.001 ** i for i in range(480)]))
    bot.warmup()
    for _ in range(3):
        bot.market.advance()
        bot.step()
    sent = []
    bot.notify.send = lambda text, **k: sent.append(text)
    bot.send_chart = lambda caption="": sent.append("chart")
    bot.comparison_text = lambda: "🔬 cmp"
    winter = pd.Timestamp("2026-12-07 08:00", tz="UTC")  # Monday 9:00 in Paris (UTC+1)
    summer = pd.Timestamp("2027-06-07 07:00", tz="UTC")  # Monday 9:00 in Paris (UTC+2)
    for close in (winter, summer, pd.Timestamp("2026-12-07 00:00", tz="UTC")):
        bot.last_bar = close - pd.Timedelta(minutes=30)
        bot._after_cycle(close)
    weekly = [m for m in sent if "Weekly report" in m]
    assert len(weekly) == 2 and all("🔬 cmp" in m for m in weekly)
    assert sent.count("chart") == 2


def _bot_before_crash(tmp_path):
    """Bot holding BTC and ETH, just before BTC falls 30% in 5 hours. Daily decisions from here."""
    up = [100 * 1.001 ** i for i in range(48 * 10)]
    crash = [up[-1] * (1 - 0.03 * k) for k in range(1, 11)]
    closes = make_prices(up + crash + [crash[-1]] * 60)
    closes["ETH"] = np.array(up + [up[-1]] * 70) * 0.05
    bot = make_bot(tmp_path, closes, max_drawdown=0.9, emergency_drop=0.2)
    bot.market.now_idx = len(up)
    bot.warmup()
    bot.market.advance()
    bot.step()
    assert bot.broker.p.qty["BTC"] > 0
    bot.cfg.ensemble.decision_every_hours = 24
    return bot, closes


def _failing(bot, n_failures):
    """The first n_failures rebalances fail like a Kraken error. Returns the reasons of every try."""
    real, tries = bot.broker.rebalance, []

    def rebalance(target, prices, reason, *a):
        tries.append(reason)
        if len(tries) <= n_failures:
            bot.broker.last_errors = ["sell BTC/EUR: NetworkError"]
            return []
        bot.broker.last_errors = []
        return real(target, prices, reason, *a)

    bot.broker.rebalance = rebalance
    return tries


def _step_until(bot, condition, limit=40):
    for i in range(limit):
        bot.market.advance()
        bot.step()
        if condition():
            return i
    raise AssertionError("condition never met")


def test_failed_emergency_sale_is_retried_at_the_next_cycle(tmp_path):
    bot, _ = _bot_before_crash(tmp_path)
    eth = bot.broker.p.qty["ETH"]
    tries = _failing(bot, 2)
    _step_until(bot, lambda: tries)
    assert _step_until(bot, lambda: bot.broker.p.qty["BTC"] == 0) == 1  # 2 failures, sold at the 3rd cycle
    assert len(tries) == 3 and all(r.startswith("emergency") for r in tries)  # allowed to use the EUR fallback
    assert bot.broker.p.qty["ETH"] == eth  # the other coin is not touched
    bot.market.advance()
    bot.step()
    assert len(tries) == 3  # done: no further order


def test_failed_emergency_sale_is_retried_after_a_restart(tmp_path):
    bot, closes = _bot_before_crash(tmp_path)
    tries = _failing(bot, 1)
    _step_until(bot, lambda: tries)
    bot2 = make_bot(tmp_path, closes, every=24, max_drawdown=0.9, emergency_drop=0.2)
    bot2.market.now_idx = bot.market.now_idx
    bot2.warmup()
    bot2.market.advance()
    bot2.step()
    assert bot2.broker.p.qty["BTC"] == 0 and bot2.broker.p.qty["ETH"] > 0


def test_given_up_emergency_sale_is_tried_again_at_the_daily_decision(tmp_path):
    bot, _ = _bot_before_crash(tmp_path)
    bot.strategy.threshold = 0.99  # the position is too small for the normal rebalance to sell it
    tries = _failing(bot, bot.MAX_RETRIES + 1)
    _step_until(bot, lambda: len(tries) == bot.MAX_RETRIES + 1)
    bot.market.advance()
    bot.step()
    assert len(tries) == bot.MAX_RETRIES + 1 and bot.broker.p.qty["BTC"] > 0  # given up for now
    _step_until(bot, lambda: bot.broker.p.qty["BTC"] == 0)
    assert bot.last_bar.hour == 23 and bot.last_bar.minute == 30  # at the midnight decision
