# CryptoBot_LZRS

A personal crypto trading bot **built for the [Kraken](https://www.kraken.com)
exchange** (Kraken Pro, spot only, no leverage), built around **honest
backtesting** before any live trading.

It only works with Kraken: live prices, order books, pairs, fees and orders
all go through Kraken's API (via [ccxt](https://github.com/ccxt/ccxt)).

> ⚠️ Personal, experimental project, shared as is. Not financial advice.
> Crypto trading can lose all the capital involved. Only use money you can
> afford to lose, and read the code before trusting it with real funds.

## Status

- [x] Strategies + honest backtest (fees, slippage, fill at the next bar)
- [x] Robust settings search (two separate periods, ranked by the worse one)
- [x] Price history download (public data, no key)
- [x] Paper trading bot (simulated orders on live Kraken prices) + Telegram
- [x] Maintenance mode (pause / resume, optionally move to the cash asset)
- [x] systemd service for the VPS
- [x] Crypto/crypto order routing (USDC as cash, EUR only when needed)
- [x] Live trading on Kraken, behind `MODE=live` (paper is the default)
- [ ] 4-6 weeks of paper trading observation before going live

## What we learned from the backtests (2022-2026)

- Fast coin jumping (binance-trade-bot style) loses in every setting: no edge
  even before fees, and fees destroy the capital at ~100+ orders/year.
- The longer the trend followed, the better, consistently across all tests.
- More fast trades = less profit, every time.
- Retained: the **ensemble** strategy on BTC/ETH/SOL/XRP (see `config.yaml`).
  Plan B: BTC-only all-or-nothing trend following.

## Strategies

| `strategy_type` | Idea | File |
|---|---|---|
| `jump` | Hold one coin (or EUR); jump when another is clearly more attractive. With one coin + safe mode = all-or-nothing trend following. | `bot/strategy.py` |
| `ensemble` | Each coin gets 1/n of the budget (x `exposure`, capped at 100% in total) and scales in/out by quarters, depending on how many trend lengths (e.g. 20/50/100/200 days) vote "up". Optional volatility targeting. | `bot/ensemble.py` |
| `rotation` | Weekly, hold the top-N coins by momentum, only if their long-term trend is up; otherwise EUR. | `bot/rotation.py` |

All strategies are pure functions of prices: the same code runs in the
backtest and in the live bot.

## Layout

```
config.yaml              all settings (basket, strategy, fees, drawdown guard)
bot/
  config.py              reads and validates config.yaml
  strategy.py            "jump" strategy
  ensemble.py            "ensemble" strategy
  rotation.py            "rotation" strategy
  live.py                live bot: run / status / pause / resume
  broker.py              paper broker (simulated orders, saved portfolio)
  routing.py             crypto/crypto order routing (direct pair, BTC / USDC, cash asset)
  market.py              live Kraken prices (public API)
  emergency.py           per-coin emergency exit
  notifier.py            Telegram notifications and commands
  i18n.py                Telegram messages in English / French
  charts.py              portfolio chart (PNG) sent on Telegram
  watchdog.py            alerts when the bot stops responding
  kraken_broker.py       REAL Kraken orders (used only with MODE=live)
  backtest.py            replays a strategy over history
  data.py                price download and loading
  synthetic.py           made-up prices for tests
scripts/
  download_data.py       download history
  run_backtest.py        run one backtest (--yearly, --no-guard, --strategy ...)
  check_pairs.py         list available Kraken pairs (EUR, USDC, BTC, ETH)
  measure_spreads.py     measure each pair's real order cost on Kraken
  preflight.py           pre-production check (keys, permissions, dry run)
  sweep.py               compare "jump" settings
  sweep_trend.py         robust search: all-or-nothing trend following
  sweep_ensemble.py      robust search: ensemble strategy
  sweep_rotation.py      robust search: rotation strategy (+ per-parameter analysis)
  walk_forward.py        walk-forward validation of the ensemble settings
  core_satellite.py      test "core + satellite" (ensemble + small momentum sleeve)
  sweep_emergency.py     test the per-coin emergency exit against the current config
deploy/
  cryptobot.service      systemd unit for the bot
  cryptobot-watchdog.service / .timer
research/                one-off studies behind the README results (not used by the bot)
tests/                   automated tests (python -m pytest)
```

## Install

```bash
git clone https://github.com/Alzaros/CryptoBot_LZRS.git
cd CryptoBot_LZRS               # the systemd units expect ~/CryptoBot_LZRS
python3 -m venv .venv          # on Debian: sudo apt install python3-venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest               # should print "passed"
```

## Secrets

```bash
cp .env.example .env && chmod 600 .env
nano .env                      # fill in Kraken + Telegram
```

`.env` is git-ignored. The Kraken key must **never** have withdrawal rights.

### Security checklist

- Kraken key: "Query funds" + "Create & modify orders" only, never
  withdrawals; restrict it to the VPS IP in Kraken's API settings.
  `python -m scripts.preflight` checks both permissions and fails if the key
  can withdraw.
- `.env` must stay `chmod 600`: the bot and `preflight` warn otherwise.
- Telegram: talk to the bot in a **private chat**. Commands are accepted from
  `TELEGRAM_CHAT_ID` only; if that id were a group, every member could
  pause the bot or sell everything.
- The Telegram token and Kraken keys are never written to the logs; errors
  keep only their type or HTTP status.
- The systemd units run as your user, never as root.
- `state/` and `logs/` hold your balances and orders (no secret): keep them
  out of the repository (already in `.gitignore`).

## Backtesting

```bash
python -m scripts.download_data --start 2022-01-01
python -m scripts.run_backtest --yearly
python -m scripts.run_backtest --start 2025-01-01 --trades
```

History comes from Binance public archives (USDT pairs), because Kraken only
serves 15 days of 30-minute bars through its API. The strategies compare
coins with each other and with their own trend, so this data is
representative.

Every result is compared with **holding BTC** and **holding the basket**. A
strategy that doesn't beat them isn't worth paying fees for.

Metrics printed for each curve: return, per-year return, max drawdown,
**DD days** (longest time below a previous peak), **Sharpe** and **Sortino**
(return per unit of risk, from daily returns), **Calmar** (per-year return /
max drawdown) and **Win mo** (share of months with a gain).

### Per-coin emergency exit

```bash
python -m scripts.sweep_emergency
python -m scripts.run_backtest --emergency 0.2
```

The strategy decides once a day, but a coin can collapse in hours (LUNA,
FTX...). With `risk.emergency_drop` set (e.g. `0.20`), the bot checks every
30 minutes: a held coin that falls 20% from its highest close of the last
24 hours is sold at once to the cash asset (`routing.cash`, USDC by default),
with a 🚨 Telegram alert, and blocked for
`emergency_cooldown_hours`. The other coins are not touched. Blocks are kept
in `state/emergency.json`, so they survive a restart, and `/status` shows them.

### Walk-forward validation

```bash
python -m scripts.walk_forward --coins BTC,ETH,SOL,XRP            # train 18 months, test 6
python -m scripts.walk_forward --coins BTC,ETH,SOL,XRP --train 12 --test 3
```

On each rolling window, the settings with the best Calmar on the train months
are picked, and only their result on the following, unseen test months is
kept. The chained test slices form an "out-of-sample" curve, compared with
the fixed settings of `config.yaml` and with holding BTC. If both are close,
the chosen settings were not just lucky.

### Core + satellite (experimental, off in the bot)

```bash
python -m scripts.download_data --coins BTC,ETH,SOL,XRP,ADA,DOT,LINK,LTC,AVAX,DOGE,ATOM,BCH
python -m scripts.core_satellite
```

Core (80-90%): the ensemble on the coins of `config.yaml`. Satellite
(10-20%): rotation momentum holding only the strongest coin of 12, with an
optional trailing stop (`rotation.trailing_stop`, also `--trailing` in
`run_backtest`). The satellite tries to ride a big rally while it can cost at
most its own share. The script compares every mix with the core alone, over
both periods and with walk-forward. The running bot does not use it.

## Crypto/crypto orders (without going through EUR)

In France, exchanges between crypto-assets (stablecoins included) are not
taxable; only sales to EUR are. `bot/routing.py` turns every rebalance into
the cheapest orders:

- a coin that shrinks pays directly for one that grows: ETH -> SOL is one
  swap instead of "sell to EUR, buy back";
- direct pair when Kraken has one (ETH/BTC, SOL/BTC...), otherwise through
  an intermediary (`routing.hubs`, e.g. XRP -> BTC -> TRX); EUR only as a last
  resort; legs sharing a pair are merged;
- out of the market, the bot holds `routing.cash`: `EUR` (each exit is a
  taxable sale) or `USDC` (never touches EUR; the EUR/USD rate moves its value).

### Where the money goes (current config: `cash: USDC`)

The bot **never sells to EUR on its own**:

| Situation | What happens |
|---|---|
| Strategy reduces a coin | swapped for another coin, or sold to **USDC** |
| Drawdown guard, per-coin emergency exit | sold to **USDC** |
| `/pause_eur` (or `pause --to-eur`) | everything sold to **USDC** (the name is historical) |
| `/pause`, a bot restart, a VPS reboot or shutdown | **nothing is sold**, positions stay as they are |
| No route to USDC at all (missing pair or price) | strategy rebalance: refused and reported on Telegram; safety exits only: EUR as a last resort |

EUR held on the account (deposits) is only ever used to buy, which is not a
taxable event in France. Withdrawing to EUR is left to you.

```bash
python -m scripts.check_pairs                      # which pairs exist on Kraken
python -m research.crypto_crypto <coinmetrics csv dir> <exchange-rates daily.csv> <cpi.csv>
```

Results 2021-01 -> 2026-05 (the free data stops in May 2026), BTC/ETH/XRP/TRX
(no SOL history in the free data), 1000 EUR at the start, 0.40% fee + 0.10%
slippage (0.20% on crypto/crypto pairs), flat tax 30% each year on sales to
EUR, everything sold to EUR at the end:

| Cash / orders | Before tax | Net after tax | Net, real (after inflation) | Max DD | Orders/yr |
|---|---|---|---|---|---|
| EUR, everything via EUR | +167% | +112% | +83% (+12%/yr) | -28% | 27 |
| EUR + direct swaps | +168% | +114% | +84% (+12%/yr) | -28% | 28 |
| **USDC + swaps (the bot)** | **+175%** | **+122%** | **+92% (+13%/yr)** | **-27%** | 32 |
| USDC + swaps (EUR/USD neutralised) | +163% | +114% | +85% (+12%/yr) | -28% | 31 |
| BTC as cash (always in crypto) | +215% | +151% | +116% (+15%/yr) | -76% | 24 |
| Hold BTC | +173% | +121% | +91% (+13%/yr) | -74% | 0 |
| Hold EUR (cash) | 0% | 0% | -14% (-3%/yr) | 0% | 0 |

Since 2021 the bot ends level with holding BTC (+122% vs +121% net), but its
worst fall is -27% instead of -74%: it sat out most of the 2022 crash. That is
its point: a similar gain with far smaller drops, not a higher gain. Without
TRX (BTC/ETH/XRP): +113% net, max DD -32%.

"Real" = deflated by French consumer price inflation (World Bank yearly
rates, github.com/datasets/cpi): +16% over the period. Inflation lowers
every option by the same factor, so the ranking does not change; it only
shows what idle euros lose.

Same strategy before tax: routing through an intermediary costs two orders,
exactly like going through EUR, so it costs nothing extra; direct pairs save
a little. The gain is the tax: with USDC it is paid once at the end instead
of every year, so the whole capital keeps compounding (BTC/ETH/XRP: +113% net
vs +81% through EUR).

### Routing settings (real Kraken pairs)

`python -m research.crypto_crypto_tune` (cash USDC, EUR/USD neutralised,
30% flat tax, net after selling everything at the end, 2021-01 -> 2026-05).
Real pairs from `check_pairs` (2026-12-02): every coin has /EUR and /USDC
except TRX (no TRX/USDC, so TRX goes through BTC); ETH, SOL, XRP and TRX have
/BTC.

| Setting | BTC/ETH/XRP/TRX | BTC/ETH/XRP |
|---|---|---|
| **Current: swaps, hubs BTC/USDC, threshold 0.8 / n** | **+114%** | **+89%** |
| No swaps (everything through USDC) | +113% | +89% |
| ETH as an extra hub | +114% | +89% |
| Crypto/crypto slippage 0.1% / 0.4% | +114% / +114% | +89% / +89% |
| Threshold 0.6 / n | +237% (max DD -39%) | +90% (max DD -40%) |
| Threshold 0.95 / n | +68% | +51% |

Swaps and hubs barely matter; the threshold is the only setting that does.
A lower threshold (0.6 / n) looks much better on 2021-2026 with 4 coins, but
on earlier periods it was clearly worse (2019-2026: +500% vs +644%; 2018-2026
on 3 coins: +194% vs +413%), it trades 2-3 times more and its drawdowns are
deeper. Picking the best value of one period would be overfitting, so 0.8 / n
is kept (and the settings are frozen, see below).

### Re-optimising for crypto/crypto (2026-12-02)

Cheaper, tax-free swaps could make a more active bot worth it.
`python -m research.crypto_crypto_optimize daily ...` sweeps 360 settings
(trend lengths, threshold, decision every 1 / 3 / 7 days, buffer, volatility
target) on both baskets, cash USDC, judged on two separate periods and after
tax. Median results by setting:

- Trading more does NOT pay: faster trend lengths, lower thresholds or
  daily vs weekly decisions add orders without adding return. Each order
  still costs the 0.40% maker fee whatever the pair.
- Weekly decisions look best in the top 15, but it is luck: shifting the
  weekday of the decision moves the result from +245% to +785% net (4 coins).
  The daily decision gives the same result every day of the week.
- Volatility target 0.5 clearly helps (lower drawdown, better worse period);
  20/50/100/200-day trends stay the best lengths.
- Conclusion: the current settings stay.

Fees: Kraken Pro tier 1 is 0.40% maker / 0.80% taker, 0.30% maker from
$2.5K of 30-day volume, 0.22% from $10K (kraken.com/pro/fees, 2026-12-02);
the Kraken app (instant buy / convert) charges 1% plus a spread, so the bot
uses Kraken Pro. Even with a 0.22% or a 0% fee, trading more (faster trends,
lower thresholds) still does not beat the current settings on both baskets.

Less time in cash (`python -m research.less_cash`): the bot sits in cash
~65% of the time. Putting that cash into the coins going up was tested (fully
invested, positions x1.5 / x2, strongest coin, x1.5 only while BTC's trend is
fully up). None wins on both baskets: the best one (x1.5 while BTC is up)
doubles the 4-coin result but adds nothing on BTC/ETH/XRP and its max
drawdown goes from -34% to -44%; results jump around between neighbouring
settings (noise). The current settings stay.

Aggressive mode (`python -m research.aggressive`, 2026-12-07): goal = more
return, deeper drawdowns accepted. 15 variants (looser or no volatility
target, no buffer, all-or-nothing per coin, slower exit, positions x1.5 / x2,
fully invested, top 1 / top 2 coins, and combinations), each on 12
neighbouring settings, judged on the median. Only positions x2 wins on both
baskets: +1338% vs +866% (BTC/ETH/XRP/TRX 2019-2026), +520% vs +416%
(BTC/ETH/XRP 2018-2026), and still wins with the 0.80% taker fee on 4 coins.
The price: max drawdown -56/-61% instead of -36/-39%, and bad years are much
worse (2018: -45% vs -3%; 2022: -36% vs -10%). It mostly adds exposure, not a
better signal: on BTC/ETH/XRP it beats exposure 1 on both periods for only 1
setting out of 12 (consistent with the less-time-in-cash test above). Adopted
as `ensemble.exposure: 2.0` for a small paper / live account that accepts
those drawdowns, with the drawdown guard raised from -30% (it would fire in
every bear market) to -50% (fired 1-2 times over 2018-2026, return almost
unchanged). `exposure: 1.0` and `max_drawdown: 0.30` give back the previous bot.

Per-pair costs: `python -m scripts.measure_spreads` reads Kraken's order
books and prints a `costs.pair_slippage` block (real price impact of each
pair) to paste in `config.yaml`; routing then picks routes with those costs.
`python -m research.crypto_crypto_optimize 30m <exchange-rates daily.csv>`
re-runs the threshold / frequency test on 30-minute bars (4 h and 12 h
decisions) with the bot's Binance data, including SOL.

## Running the paper bot

```bash
python -m bot.live run         # foreground, Ctrl+C to stop (good for a first try)
python -m bot.live status      # portfolio, weights, P&L
```

As a service (starts on boot, restarts on failure):

```bash
# the unit files say YOUR_USER: this fills in your login (paths assume ~/CryptoBot_LZRS)
sed "s/YOUR_USER/$USER/g" deploy/cryptobot.service | sudo tee /etc/systemd/system/cryptobot.service
sudo systemctl daemon-reload
sudo systemctl enable --now cryptobot
journalctl -u cryptobot -f
```

The bot checks prices every 30 minutes, applies the drawdown guard each time,
and takes strategy decisions at the configured frequency (daily at midnight
UTC with the current config). Telegram gets: startup, every order, guard
alerts, errors (at most one per hour) and a daily summary.

### Maintenance (VPS updates, reboots)

Positions are saved on disk (and, in live mode, held on Kraken), so a reboot
loses nothing: indicators are rebuilt from Kraken history at startup.
Stopping the bot or the VPS sells nothing. If you prefer to be out of the
market during maintenance:

```bash
python -m bot.live pause --to-eur   # sells everything to the cash asset (USDC), max 30 min
sudo apt update && sudo apt upgrade && sudo reboot
python -m bot.live resume           # trading restarts at the next cycle
```

`python -m bot.live pause` (without `--to-eur`) stops trading but keeps the
positions. `resume` also clears a pause triggered by the drawdown guard.

### Telegram commands

Only your `TELEGRAM_CHAT_ID` can use them; anyone else is ignored.

Send `/menu` (or `/start`) to get a **button menu**; the commands below also
appear in Telegram's "Menu" button. Pause / resume buttons ask for a
confirmation first.

| Command | Effect |
|---|---|
| `/menu` | button menu |
| `/status` | portfolio and positions |
| `/chart` | portfolio curve vs holding BTC (image) |
| `/orders` | last 10 orders |
| `/report` | performance over 7 days and since start, vs holding BTC |
| `/compare` | paper trading vs backtest over the same period |
| `/pause` | stop trading, keep positions |
| `/pause_eur` | stop trading and sell everything to the cash asset (USDC) |
| `/resume` | trade again (also after a drawdown-guard pause) |
| `/lang` | messages in English or French |

Messages are in the language set by `language` in `config.yaml` (`en` or
`fr`). `/lang` (or the 🌐 button) switches it; the choice is saved in
`state/language.json` and also used by the watchdog. Strategy details
(e.g. "trend: BTC 75%") stay in English. Translations live in `bot/i18n.py`;
a test fails if a message has no French version.

A daily summary is sent at midnight UTC, and a weekly report + chart + paper-vs-backtest comparison
every Monday at 9:00 Paris time (`reports` in `config.yaml`).
Everything is centralised in Telegram: no web page to expose.

### Settings freeze and paper vs backtest

`config.yaml` is **frozen since 2026-12-07** (aggressive mode; first freeze 2026-12-03) (`frozen_since`). SOL, XRP and
TRX were picked knowing their past, so only prices seen after the freeze are
a fair test, and every change restarts the 4-6 weeks of observation. The bot
keeps a fingerprint of the settings in `state/freeze.json`, says on Telegram
when they change, and the weekly report shows the weeks observed. Telegram
language and report time are not part of the freeze.

For a clean start at the freeze, reset the simulated portfolio once (the old
run is archived in `state/archive/`):

```bash
sudo systemctl stop cryptobot
.venv/bin/python -m bot.live reset-paper
sudo systemctl start cryptobot
```

`bot/compare.py` replays the backtest on the prices the bot recorded itself,
over the same period and with the same capital, and compares performance,
drawdown, rebalances, orders and fees + slippage. A gap above 2 points is
flagged. It is in the Monday report, behind `/compare`, and in the shell:
`python -m scripts.compare_paper`.

### Safety checks every cycle

- **Balance reconciliation** (live only): between two cycles only the bot's
  own orders may move the Kraken balances. Any other change (deposit,
  withdrawal, manual order) pauses the bot with an alert; `/resume` accepts
  the new balances and moves the deposit / withdrawal into the start value.
- **Maker fill rate** (live only): each order records the share filled as
  maker (0.40%) vs the market-order fallback (0.80%); shown in `/orders` and
  the weekly report, next to the fee rate really paid.
- **Stale prices**: alert when Kraken gives no new 30-minute bar for 90 min,
  or a coin's price has not moved for 4 hours.
- **USDC peg**: alert when 1 USDC < 0.98 $ (the cash is held in USDC).

### Tax export (France only)

Every order is also written to `state/fills.csv` (`state/live/fills.csv` in
live mode): date, pair, quantities, price in EUR, fee, whether it is a
taxable sale to EUR and the total portfolio value at that time.

```bash
python -m scripts.export_tax_csv --mode live --year 2027 --out kraken-2027.csv
```

The tax columns follow **French** rules for individuals resident in France
only: exchanges between crypto-assets (USDC included) are not taxable, a sale
for EUR is (form 2086, "prix total d'acquisition" method, which needs the
portfolio value), and the foreign Kraken account is declared every year
(form 3916-bis). Not tax advice. Keep Kraken's own export (History > Export)
next to it.

### Backups

```bash
mkdir -p ~/CryptoBot_LZRS/backups
sed "s/YOUR_USER/$USER/g" deploy/cryptobot-backup.service | sudo tee /etc/systemd/system/cryptobot-backup.service
sudo cp deploy/cryptobot-backup.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now cryptobot-backup.timer
sudo systemctl start cryptobot-backup   # a first backup now
```

Every night `state/` is archived in `backups/` (30 kept); on Mondays the
archive is also sent to your Telegram chat, a copy outside the VPS. Restore:
stop the bot, `tar -xzf backups/state-<date>.tar.gz`, start it again.

### Hardening

The units run with `ProtectSystem=strict`, `ProtectHome=read-only`,
`NoNewPrivileges` and the usual sandboxing: the bot can only write to
`state/` and `logs/` (those folders must exist). `systemd-analyze security
cryptobot` shows the score. Also recommended: restrict the Kraken API key to
the VPS IP address (Kraken > Settings > API > edit the key), and run the bot
under a dedicated user without sudo (the units take any login in place of
`YOUR_USER`).

### Watchdog

```bash
sed "s/YOUR_USER/$USER/g" deploy/cryptobot-watchdog.service | sudo tee /etc/systemd/system/cryptobot-watchdog.service
sudo cp deploy/cryptobot-watchdog.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now cryptobot-watchdog.timer
```

Every 15 minutes, as a separate process (so it still works when the bot is
dead), it sends a Telegram alert, then a "back to normal" message, when:
- the bot has not completed a cycle for 75 min (crashed, stuck, no network);
- the bot missed its strategy decision (none for `decision_every_hours` + 2 h),
  unless it is paused.

## Live trading (off by default)

The bot runs in paper mode (simulated orders) unless `.env` says `MODE=live`.
Switching to real orders is only that line, then a restart:

```bash
python -m scripts.preflight          # first: keys, permissions, Telegram, dry run
# in .env: MODE=live
sudo systemctl restart cryptobot     # Telegram then says [LIVE] / [RÉEL]
```

Back to paper: `MODE=paper` and restart.

- `bot/kraken_broker.py`: post-only limit orders at the best price (maker
  fee), re-posted every `costs.limit_reprice_s`, market order for what is
  left after `costs.limit_order_wait_s`; Kraken precision and minimum sizes.
- Live state is kept apart in `state/live/` (peak for the drawdown guard,
  start value, orders, equity history, pause file), so the paper history never
  mixes with the real account. `python -m bot.live status|pause|resume` and
  the watchdog follow `MODE`.
- The bot manages the whole Kraken account (see below). Assets with no EUR
  price (staked `ETH.F`, dust) are left out of its value and never traded.
- Safety of real orders: a buy is sized so that its cost plus the taker fee
  (`costs.taker_fee_rate`) always fits in the balance; every order carries the
  bot's Kraken `userref`, and the bot's own orders left open by a
  crash are cancelled before the next rebalance (orders placed by hand are
  never touched). A failed order does not stop the others: Telegram lists the
  failures and the rebalance is tried again at the next cycles (4 times).
  A failed per-coin emergency sale is retried the same way, also after a
  restart, and once more at each daily decision while the coin is blocked.
- No hidden sale to EUR: when the cash asset is not EUR, the safety exits
  (drawdown guard, emergency exit, `/pause_eur`) sell to USDC like everything
  else. Only when no route to USDC exists (missing pair or price) does a
  strategy rebalance get refused and reported, while a safety exit may then
  fall back to EUR as a last resort.
- Deposits and withdrawals change the account value: a withdrawal of 50% or
  more (`risk.max_drawdown`) looks like a crash to the drawdown guard and would sell everything to USDC.
  Pause the bot (`/pause`) before moving money, then `/resume`.
- `ensemble.btc_filter` (off): altcoins only when BTC's own trend is up.
  Compare before enabling:
  `python -m scripts.run_backtest --no-guard --yearly` vs the same with `--btc-filter`.

### Pre-production check (no real order)

```bash
python -m scripts.preflight                # on the VPS, with the keys in .env
python -m scripts.preflight --no-telegram
```

Checks the keys, the pairs, the "Query funds" and "Create & modify orders"
permissions (a BTC/EUR order sent with `validate=true`: Kraken checks it but
never places it), that the key has NO withdrawal permission, your real fee vs
`costs.fee_rate`, and Telegram. Then a dry run on your real balances: what the
bot would do at the next daily decision, with estimated fees and any sale to
EUR (taxable). Nothing is sent to Kraken.

What live mode does with an account that already holds coins: it manages
EVERY asset with a EUR price (EUR, BTC, ETH, USDC...). At the first decision
where a gap exceeds the threshold, it moves every coin to its target weight
and turns leftover EUR (5 EUR or more) into the cash asset (USDC) or into
coins. Buying with EUR is not a taxable event in France; selling to EUR is.
Staked / Earn balances (e.g. `ETH.F`) have no price and are left alone.
