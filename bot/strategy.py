"""
"Jump" strategy: hold ONE coin of the basket (or EUR) at a time.

Two flavours, picked with strategy.mode:
  - "reversion": jump to the coin that became clearly "cheap" relative to the
    one held (binance-trade-bot style coin jumping).
  - "momentum": jump to the coin that became clearly stronger. With a single
    coin and the safe mode this becomes plain all-or-nothing trend following
    (e.g. BTC when its trend is up, EUR otherwise).

How "cheap" / "strong" is measured:
  For each coin we keep an exponential moving average (EMA) of log(price) and
  look at the gap between the current price and that average:
      dev = log(price) - EMA(log(price))
  A dev of +0.03 means "about 3% above its normal price".
  We only jump when the advantage beats the fees (two orders: H -> EUR -> C,
  or one order through a direct pair) plus a safety margin.

This module never talks to Kraken: it takes prices and returns a decision.
The SAME code is used by the backtest and by the live bot, so backtest
results match what the bot will actually do.
"""

from dataclasses import dataclass

import numpy as np

from bot.config import Config

# Special value meaning "we hold EUR, not a coin".
CASH = None


@dataclass
class Decision:
    target: int | None  # index of the coin to hold, or CASH (None) for EUR
    reason: str  # human-readable explanation (sent to Telegram)


class JumpStrategy:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        s = cfg.strategy
        if s.safe_reenter_above >= s.safe_exit_below:
            raise ValueError("safe_reenter_above must be smaller than safe_exit_below")

        self.min_hold_bars = s.min_hold_hours / cfg.bar_hours
        # Hours of data needed before trusting the averages.
        self.warmup_hours = max(s.ratio_ema_hours, s.market_ema_hours if s.safe_mode else 0)

        # Cost of one order (fee + slippage), as a fraction.
        self.cost_per_order = cfg.costs.fee_rate + cfg.costs.slippage
        self.cost_direct = cfg.costs.fee_rate + cfg.costs.direct_slippage
        self.direct = {c.upper() for c in cfg.costs.direct_pairs}

        # Internal state (updated on every bar).
        self.ema_short: np.ndarray | None = None
        self.ema_long: np.ndarray | None = None
        self.hours_seen = 0.0
        self.in_safe_mode = False
        self.uptrend: np.ndarray | None = None  # green light per coin (safe_scope="coin")
        self.is_decision_bar = True
        self._logp: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Indicator updates
    # ------------------------------------------------------------------
    def on_bar(self, closes: np.ndarray, bar_open_time=None, bar_hours: float | None = None) -> None:
        """Call once per CLOSED bar with the close of every coin (cfg.coins order).

        bar_hours lets the live bot warm up with longer bars (e.g. daily
        candles, since Kraken only serves 720 bars per request) and then
        continue with 30-minute bars.
        """
        bh = bar_hours or self.cfg.bar_hours
        s = self.cfg.strategy
        logp = np.log(np.asarray(closes, dtype=float))
        if self.ema_short is None:
            self.ema_short, self.ema_long = logp.copy(), logp.copy()
        else:
            a_short = 2 / (max(1.0, s.ratio_ema_hours / bh) + 1)
            a_long = 2 / (max(1.0, s.market_ema_hours / bh) + 1)
            self.ema_short += a_short * (logp - self.ema_short)
            self.ema_long += a_long * (logp - self.ema_long)
        self.hours_seen += bh
        self._logp = logp

        # Is this a decision bar? We look at the bar's CLOSE time.
        every = s.decision_every_hours
        if bar_open_time is None or every <= bh:
            self.is_decision_bar = True
        else:
            close_ts = bar_open_time.timestamp() + bh * 3600
            self.is_decision_bar = round(close_ts) % round(every * 3600) == 0

    @property
    def ready(self) -> bool:
        return self.hours_seen >= self.warmup_hours

    # ------------------------------------------------------------------
    # Decision
    # ------------------------------------------------------------------
    def decide(self, holding: int | None, bars_since_trade: float) -> Decision:
        """What should we hold now?

        holding          : what we hold (coin index, or CASH)
        bars_since_trade : bars elapsed since the last order
        """
        coins = self.cfg.coins
        s = self.cfg.strategy

        if self.ema_short is None or not self.ready:
            return Decision(holding, f"warmup ({self.hours_seen:.0f}/{self.warmup_hours:.0f} h)")
        if not self.is_decision_bar:
            return Decision(holding, "not a decision time")

        dev = self._logp - self.ema_short  # each coin vs its normal price
        # Attractiveness of each coin for the chosen mode:
        #  reversion -> the further below its normal price, the better
        #  momentum  -> the further above, the better
        appeal = -dev if s.mode == "reversion" else dev
        label = "cheapest" if s.mode == "reversion" else "strongest"
        eligible = np.ones(len(coins), dtype=bool)  # coins we are allowed to hold

        # --- 1. Safe mode ----------------------------------------------------
        if s.safe_mode:
            long_dev = self._logp - self.ema_long  # each coin vs its long-term trend
            if s.safe_scope == "basket":
                market_dev = float(np.mean(long_dev))
                if not self.in_safe_mode and market_dev < -s.safe_exit_below:
                    self.in_safe_mode = True
                elif self.in_safe_mode and market_dev > -s.safe_reenter_above:
                    self.in_safe_mode = False
                if self.in_safe_mode:
                    return Decision(CASH, f"safe mode: market {market_dev:+.1%} vs its long-term trend")
            else:
                # Green / red light per coin, with hysteresis.
                if self.uptrend is None:
                    self.uptrend = long_dev > -s.safe_reenter_above
                self.uptrend = np.where(self.uptrend, long_dev >= -s.safe_exit_below, long_dev > -s.safe_reenter_above)
                eligible = self.uptrend.copy()
                if not eligible.any():
                    return Decision(CASH, "safe mode: no coin in an uptrend")
                if holding is not CASH and not eligible[holding]:
                    return Decision(CASH, f"safe mode: {coins[holding]} {long_dev[holding]:+.1%} vs its long-term trend")

        appeal = np.where(eligible, appeal, -np.inf)

        # --- 2. In EUR: buy the most attractive coin -------------------------
        if holding is CASH:
            best = int(np.argmax(appeal))
            return Decision(best, f"entry: {coins[best]} (dev {dev[best]:+.1%}, {label} of the basket)")

        # --- 3. Too soon since the last jump? --------------------------------
        if bars_since_trade < self.min_hold_bars:
            return Decision(holding, "minimum time between jumps")

        # --- 4. Look for a better candidate ----------------------------------
        # advantage[c] > 0: coin c is more attractive than the one held.
        advantage = appeal - appeal[holding]
        advantage[holding] = -np.inf
        if not np.isfinite(advantage).any():
            return Decision(holding, f"keep {coins[holding]} (no other candidate)")
        # Cost of each possible jump: 1 order with a direct pair, otherwise 2.
        cost = np.array([self.jump_cost(holding, c) for c in range(len(coins))])
        best = int(np.argmax(advantage - cost))
        needed = cost[best] + s.jump_margin
        if advantage[best] > needed:
            return Decision(best, f"jump: {coins[holding]} -> {coins[best]}, advantage {advantage[best]:.2%} > {needed:.2%}")
        return Decision(holding, f"keep {coins[holding]} (best advantage {advantage[best]:.2%} < {needed:.2%})")

    def is_direct(self, a: int, b: int) -> bool:
        """Is there a direct pair between coins a and b?"""
        coins = self.cfg.coins
        return coins[a] in self.direct or coins[b] in self.direct

    def jump_cost(self, a: int, b: int) -> float:
        return self.cost_direct if self.is_direct(a, b) else 2 * self.cost_per_order
