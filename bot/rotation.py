"""
"Rotation" momentum strategy: hold the strongest coins of the moment.

How it works (the most studied approach in crypto):
1. Regularly (weekly by default), rank every coin of the basket by its recent
   strength (momentum): how far it is above its 30- and 90-day averages.
2. Keep the top N (3 by default), equally weighted.
3. Safety filter: a coin only qualifies if its long-term trend is up (price
   above its 100-day average). If fewer than N coins qualify, the remaining
   share stays in EUR. In a bear market the bot is therefore fully in EUR.
4. Optional: scale down coins that are too volatile (volatility target).
5. Optional: trailing stop. A held coin that falls X% from its best close
   since it was bought is sold right away (without waiting for the weekly
   decision) and stays out until the next scheduled decision.

Same interface as EnsembleStrategy: used by both the backtest and the bot.
"""

import numpy as np

from bot.config import Config


class RotationStrategy:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        r = cfg.rotation
        self.mom_h = np.array([d * 24 for d in r.lookback_days], dtype=float)
        self.trend_h = (r.trend_days or 0) * 24
        self.ema_mom: np.ndarray | None = None  # (n_lookbacks, n_coins)
        self.ema_trend: np.ndarray | None = None
        self.var: np.ndarray | None = None
        self.prev_logp: np.ndarray | None = None
        self.hours_seen = 0.0
        self.is_decision_bar = True
        # Trailing stop state.
        self.last_weights: np.ndarray | None = None
        self.peak: np.ndarray | None = None  # best close since entry (held coins)
        self.stopped: set[int] = set()
        self.stop_only = False  # this decision bar was triggered by a stop alone

    @staticmethod
    def _alpha(hours, bar_hours):
        return 2 / (np.maximum(1.0, np.asarray(hours, dtype=float) / bar_hours) + 1)

    def on_bar(self, closes: np.ndarray, bar_open_time=None, bar_hours: float | None = None) -> None:
        bh = bar_hours or self.cfg.bar_hours
        logp = np.log(np.asarray(closes, dtype=float))
        if self.ema_mom is None:
            self.ema_mom = np.tile(logp, (len(self.mom_h), 1))
            self.ema_trend = logp.copy()
            self.var = np.full(len(logp), np.nan)
        else:
            self.ema_mom += self._alpha(self.mom_h, bh)[:, None] * (logp - self.ema_mom)
            if self.trend_h:
                self.ema_trend += self._alpha(self.trend_h, bh) * (logp - self.ema_trend)
            r2 = (logp - self.prev_logp) ** 2 / bh
            a = self._alpha(30 * 24, bh)
            self.var = np.where(np.isnan(self.var), r2, self.var + a * (r2 - self.var))
        self.prev_logp = logp
        self.hours_seen += bh

        every = self.cfg.rotation.decision_every_hours
        if bar_open_time is None or every <= bh:
            scheduled = True
        else:
            close_ts = bar_open_time.timestamp() + bh * 3600
            scheduled = round(close_ts) % round(every * 3600) == 0

        new_stop = self._check_stops(np.asarray(closes, dtype=float))
        self.is_decision_bar = scheduled or new_stop
        self.stop_only = new_stop and not scheduled

    def _check_stops(self, closes: np.ndarray) -> bool:
        """Update the peaks of held coins; True if a stop was just hit."""
        ts = self.cfg.rotation.trailing_stop
        if not ts or self.last_weights is None:
            return False
        hit = False
        for i in np.flatnonzero(self.last_weights > 0):
            self.peak[i] = max(self.peak[i], closes[i])
            if i not in self.stopped and closes[i] < self.peak[i] * (1 - ts):
                self.stopped.add(i)
                hit = True
        return hit

    @property
    def ready(self) -> bool:
        return self.hours_seen >= max(self.mom_h.max(), self.trend_h)

    def target_weights(self) -> tuple[np.ndarray, str]:
        coins = self.cfg.coins
        if self.stop_only:
            # Stop hit between two scheduled decisions: only sell the stopped
            # coins, keep the others as they are.
            w = self.last_weights.copy()
            w[list(self.stopped)] = 0.0
            self._remember(w)
            names = ", ".join(coins[i] for i in sorted(self.stopped))
            return w, f"trailing stop: {names} fell {self.cfg.rotation.trailing_stop:.0%} from its peak"
        self.stopped.clear()
        w, reason = self._rank()
        self._remember(w)
        return w, reason

    def _remember(self, w: np.ndarray) -> None:
        """Keep the target and reset the peak of newly bought coins."""
        closes = np.exp(self.prev_logp)
        if self.peak is None:
            self.peak = closes.copy()
        before = self.last_weights if self.last_weights is not None else np.zeros_like(w)
        new = (w > 0) & (before == 0)
        self.peak = np.where(new, closes, self.peak)
        self.last_weights = w.copy()

    def _rank(self) -> tuple[np.ndarray, str]:
        r = self.cfg.rotation
        coins = self.cfg.coins
        score = (self.prev_logp[None, :] - self.ema_mom).mean(axis=0)
        ok = np.ones(len(coins), dtype=bool)
        if self.trend_h:
            ok = self.prev_logp - self.ema_trend > r.trend_buffer
        ok &= score > 0  # positive momentum required

        order = [i for i in np.argsort(-score) if ok[i]][: r.top_n]
        w = np.zeros(len(coins))
        if order:
            w[order] = 1 / r.top_n  # equal weights; any missing share stays in EUR
        if r.target_vol:
            ann_vol = np.sqrt(self.var * 24 * 365)
            w *= np.clip(r.target_vol / np.maximum(ann_vol, 1e-9), 0, 1)

        picked = ", ".join(f"{coins[i]} ({score[i]:+.0%})" for i in order) or "none (all in EUR)"
        return w, f"rotation: {picked}"
