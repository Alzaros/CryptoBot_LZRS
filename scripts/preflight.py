"""
Pre-production check: is everything ready for real trading? NO real order.

Run it on the VPS, with KRAKEN_API_KEY / KRAKEN_API_SECRET and the Telegram
settings in .env:

    python -m scripts.preflight
    python -m scripts.preflight --no-telegram     # skip the Telegram test message

Checks, in order:
  1. Keys present in .env.
  2. Kraken public API reachable, every pair the routing needs exists.
  3. "Query funds": balances can be read (lists what the account holds).
  4. Your real fee (maker / taker) vs costs.fee_rate in config.yaml.
  5. "Create & modify orders": a BTC/EUR order sent with validate=true.
     Kraken checks it and answers, but never places it.
  6. "Withdraw funds" must be OFF: if the key can list withdrawal methods,
     it can probably withdraw too -> FAIL.
  7. Telegram: sends a test message.
  8. Dry run: warms the strategy on Kraken history, then shows what the bot
     would do with the REAL balances at the next daily decision (orders,
     estimated fees, any sale to EUR). Nothing is sent to Kraken.

Exit code 0 when nothing failed (warnings are allowed), 1 otherwise.
"""

import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd

from bot.broker import PaperBroker, plan_rebalance
from bot.config import Config, load_config
from bot.i18n import t
from bot.notifier import Notifier

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


class Report:
    def __init__(self):
        self.failed = False

    def line(self, status: str, text: str) -> None:
        self.failed |= status == FAIL
        print(f"[{status}] {text}")


def needed_pairs(cfg: Config) -> list[str]:
    """Pairs the live bot needs: each coin priced in the quote currency (bars,
    prices), and the cash asset / hubs priced in it too (their EUR value)."""
    r = cfg.routing
    assets = [*cfg.coins, *(a for a in [r.cash, *r.hubs] if a not in cfg.coins and a != cfg.quote)]
    return [f"{a}/{cfg.quote}" for a in dict.fromkeys(assets)]


def describe_plan(cfg: Config, target: np.ndarray, held: dict[str, float], prices: dict[str, float],
                  pairs, leg_cost, min_order: float = 5.0) -> tuple[list[str], float, float]:
    """Text lines for the orders a rebalance would send, the estimated fees and
    the EUR value sold to EUR (the only taxable part in France)."""
    legs = plan_rebalance(cfg, target, held, prices, pairs, leg_cost, min_order)
    lines, fees, to_eur = [], 0.0, 0.0
    for leg in legs:
        fee = leg.value * cfg.costs.fee_rate
        fees += fee
        taxable = leg.dst == "EUR"
        to_eur += leg.value if taxable else 0.0
        lines.append(f"  {leg.side:<4} {leg.symbol:<10} {leg.src:>5} -> {leg.dst:<5} {leg.value:>10.2f} EUR"
                     f"   fee ~{fee:.2f} EUR{'   TAXABLE (sale to EUR)' if taxable else ''}")
    return lines, fees, to_eur


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--no-telegram", action="store_true")
    args = p.parse_args()

    import ccxt

    from bot.live import Bot, env_file_too_open, load_env
    from bot.market import KrakenMarket

    load_env()
    cfg = load_config(args.config)
    rep = Report()

    # 1. Keys
    if env_file_too_open():
        rep.line(FAIL, ".env is readable by other users of the VPS: run chmod 600 .env")
    key, secret = os.getenv("KRAKEN_API_KEY"), os.getenv("KRAKEN_API_SECRET")
    if not (key and secret):
        rep.line(FAIL, "KRAKEN_API_KEY / KRAKEN_API_SECRET missing from .env: the private checks are skipped")
    else:
        rep.line(OK, "Kraken keys found in .env")
    ex = ccxt.kraken({"enableRateLimit": True, **({"apiKey": key, "secret": secret} if key and secret else {})})

    # 2. Public API and pairs
    try:
        markets = ex.load_markets()
        missing = [s for s in needed_pairs(cfg) if s not in markets]
        if missing:
            rep.line(FAIL, f"pairs missing on Kraken: {', '.join(missing)}")
        else:
            rep.line(OK, f"Kraken public API reachable, {len(needed_pairs(cfg))} needed pairs found")
    except Exception as e:  # noqa: BLE001
        rep.line(FAIL, f"Kraken public API unreachable ({type(e).__name__}: {e})")
        sys.exit(1)

    balances: dict[str, float] = {}
    if key and secret:
        # 3. Balances
        try:
            total = ex.fetch_balance().get("total", {})
            balances = {a: float(q) for a, q in total.items() if q}
            rep.line(OK, "balances read (\"Query funds\" permission): "
                     + (", ".join(f"{q:g} {a}" for a, q in sorted(balances.items())) or "empty account"))
        except Exception as e:  # noqa: BLE001
            rep.line(FAIL, f"cannot read balances: enable \"Query funds\" on the key ({type(e).__name__}: {e})")

        # 4. Fees
        try:
            f = ex.fetch_trading_fee("BTC/EUR")
            status = OK if f["maker"] <= cfg.costs.fee_rate + 1e-9 else WARN
            rep.line(status, f"your BTC/EUR fees: maker {f['maker']:.2%}, taker {f['taker']:.2%} "
                     f"(config.yaml costs.fee_rate = {cfg.costs.fee_rate:.2%})")
        except Exception as e:  # noqa: BLE001
            rep.line(WARN, f"could not read your fees ({type(e).__name__}: {e})")

        # 5. Order permission, without placing anything
        try:
            m = markets["BTC/EUR"]
            last = ex.fetch_ticker("BTC/EUR")["last"]
            qty = max(float((m.get("limits", {}).get("amount") or {}).get("min") or 0.0001), 0.0001)
            ex.privatePostAddOrder({"pair": m["id"], "type": "buy", "ordertype": "limit",
                                    "price": ex.price_to_precision("BTC/EUR", last * 0.5),
                                    "volume": ex.amount_to_precision("BTC/EUR", qty),
                                    "oflags": "post", "validate": True})
            rep.line(OK, "test order accepted by Kraken with validate=true (not placed): trading permission OK")
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "Permission denied" in msg:
                rep.line(FAIL, "the key cannot create orders: enable \"Create & modify orders\"")
            elif "Insufficient funds" in msg:
                rep.line(OK, "trading permission OK (Kraken only complained about funds for the test order)")
            else:
                rep.line(WARN, f"test order rejected ({type(e).__name__}: {msg})")

        # 6. Withdrawals must be off
        try:
            ex.privatePostWithdrawMethods({"asset": "XBT"})
            rep.line(FAIL, "the key can see withdrawal methods: it probably has \"Withdraw funds\". "
                     "Create a new key WITHOUT any withdrawal or funding permission")
        except Exception as e:  # noqa: BLE001
            if "Permission denied" in str(e):
                rep.line(OK, "no withdrawal permission on the key")
            else:
                rep.line(WARN, f"could not check the withdrawal permission ({type(e).__name__}: {e})")

    # 7. Telegram
    if args.no_telegram:
        rep.line(WARN, "Telegram test skipped (--no-telegram)")
    else:
        n = Notifier()
        if not n.enabled:
            rep.line(FAIL, "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing from .env")
        elif n.send(t("✅ CryptoBot_LZRS preflight: Telegram works. No order was placed.")):
            rep.line(OK, "Telegram test message sent")
        else:
            rep.line(FAIL, "Telegram did not accept the message (token or chat id wrong?)")

    # 8. Dry run with the real balances
    print("\n--- Dry run: what the bot would do with these balances (nothing is sent) ---")
    with tempfile.TemporaryDirectory() as tmp:
        bot = Bot(cfg, KrakenMarket(cfg), PaperBroker(cfg, f"{tmp}/paper.json"), Notifier(token="", chat_id=""),
                  state_dir=tmp)
        bot.warmup()
        prices = {**bot.prices}
        for a in {*balances, cfg.routing.cash, *cfg.routing.hubs} - set(cfg.coins) - {"EUR"}:
            try:
                prices[a] = bot.market.price(a)
            except Exception:  # noqa: BLE001, S110 - e.g. staked "ETH.F": not managed
                pass
        held = {a: q * {**prices, "EUR": 1.0}[a] for a, q in balances.items() if a in prices or a == "EUR"}
        ignored = sorted(a for a in balances if a not in held)
        total = sum(held.values())
        print(f"Account value managed by the bot: {total:.2f} EUR")
        for a, v in sorted(held.items(), key=lambda x: -x[1]):
            print(f"  {a:<5} {v:>10.2f} EUR  {v / total:>6.1%}" if total else f"  {a}")
        if ignored:
            rep.line(WARN, f"held but ignored (no EUR price, e.g. staked or Earn): {', '.join(ignored)}")
        if not total:
            print("Empty account: nothing to plan.")
            sys.exit(1 if rep.failed else 0)
        current = np.array([held.get(c, 0.0) / total for c in cfg.coins])
        target, reason, should_trade = bot.strategy.target(current, 1e9)
        if bot.emergency.enabled:
            blocked, note = bot.emergency.apply(target, bot.last_bar + pd.Timedelta(hours=cfg.bar_hours))
            if note:
                target, reason = blocked, reason + note
        print(f"\nStrategy now: {reason}")
        print("  " + "  ".join(f"{c} {w:.0%}->{x:.0%}" for c, w, x in zip(cfg.coins, current, target)))
        print(f"  cash ({cfg.routing.cash}) {1 - current.sum():.0%}->{1 - target.sum():.0%}")
        lines, fees, to_eur = describe_plan(cfg, target, held, prices, kb_pairs(markets, cfg),
                                            bot.broker.leg_cost)
        verdict = ("a gap exceeds the rebalance threshold: these orders WOULD be sent at the next decision "
                   "(midnight UTC)" if should_trade else
                   "no gap above the rebalance threshold: NO order at the next decision; "
                   "these orders would only be sent once the strategy moves enough")
        print(f"\n{verdict}:")
        print("\n".join(lines) or "  (none)")
        print(f"Estimated fees: {fees:.2f} EUR ({fees / total:.2%} of the account). "
              f"Sold to EUR (taxable): {to_eur:.2f} EUR.")
    print("\nPreflight " + ("FAILED: fix the [FAIL] lines above." if rep.failed else "passed."))
    sys.exit(1 if rep.failed else 0)


def kb_pairs(markets: dict, cfg: Config) -> set[tuple[str, str]]:
    from bot.broker import default_pairs

    return {(m["base"], m["quote"]) for m in markets.values()
            if "base" in m and m.get("spot", True) and m.get("active", True) is not False} or default_pairs(cfg)


if __name__ == "__main__":
    main()
