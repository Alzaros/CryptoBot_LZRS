"""
"Ensemble" trend strategy with partial positions.

Finer than all-or-nothing (100% BTC or 100% EUR):

1. For each coin, look at its trend over SEVERAL lengths (by default 10, 20,
   50 and 100 days). Each length votes: 1 if price is above its average,
   0 otherwise. Score = average of the votes -> 0%, 25%, 50%, 75% or 100%.
   The bot therefore scales in and out GRADUALLY instead of betting
   everything on one threshold. A false signal on one length costs a quarter.

2. Volatility targeting (optional): when a coin gets very jumpy, hold less of
   it. We aim at a target annual volatility (e.g. 60%); if the coin runs at
   120%, only half the position is kept.

3. The budget is split equally between the coins of the basket.
   Target weight of a coin = (exposure / n_coins) x score x volatility scale,
   scaled back so the total never exceeds 100% (no leverage).
   The rest stays in the cash asset (routing.cash, e.g. USDC).

4. To avoid paying fees for nothing, we only rebalance when the gap between
   the current and the target position exceeds a threshold (e.g. 15%).

Like JumpStrategy, this module never talks to Kraken.
"""

import numpy as np

from bot.config import Config


class EnsembleStrategy:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        e = cfg.ensemble
        self.horizons_h = np.array([d * 24 for d in e.horizons_days], dtype=float)
        self.ema: np.ndarray | None = None  # (n_horizons, n_coins), on log(price)
        self.var: np.ndarray | None = None  # smoothed variance of returns, per hour
        self.prev_logp: np.ndarray | None = None
        self.hours_seen = 0.0
        self.is_decision_bar = True

    def _alphas(self, bar_hours: float) -> np.ndarray:
        n = np.maximum(1.0, self.horizons_h / bar_hours)
        return (2 / (n + 1))[:, None]

    def on_bar(self, closes: np.ndarray, bar_open_time=None, bar_hours: float | None = None) -> None:
        """One closed bar. bar_hours allows warming up with longer bars."""
        bh = bar_hours or self.cfg.bar_hours
        logp = np.log(np.asarray(closes, dtype=float))
        if self.ema is None:
            self.ema = np.tile(logp, (len(self.horizons_h), 1))
            self.var = np.full(len(logp), np.nan)
        else:
            self.ema += self._alphas(bh) * (logp - self.ema)
            # Volatility: variance smoothed over ~30 days, normalised per hour.
            r2 = (logp - self.prev_logp) ** 2 / bh
            a = 2 / (max(1.0, 30 * 24 / bh) + 1)
            self.var = np.where(np.isnan(self.var), r2, self.var + a * (r2 - self.var))
        self.prev_logp = logp
        self.hours_seen += bh

        every = self.cfg.ensemble.decision_every_hours
        if bar_open_time is None or every <= bh:
            self.is_decision_bar = True
        else:
            close_ts = bar_open_time.timestamp() + bh * 3600
            self.is_decision_bar = round(close_ts) % round(every * 3600) == 0

    @property
    def ready(self) -> bool:
        return self.hours_seen >= self.horizons_h.max()

    def target_weights(self) -> tuple[np.ndarray, str]:
        """Target weight of each coin (sum <= 1, the rest in the cash asset)."""
        e = self.cfg.ensemble
        coins = self.cfg.coins
        n = len(coins)
        votes = self.prev_logp[None, :] - self.ema > e.buffer  # (horizons, coins)
        score = votes.mean(axis=0)

        scale = np.ones(n)
        if e.target_vol:
            ann_vol = np.sqrt(self.var * 24 * 365)
            scale = np.clip(e.target_vol / np.maximum(ann_vol, 1e-9), 0, 1)

        w = score * scale / n * e.exposure
        if w.sum() > 1:  # never more than the whole portfolio (no leverage)
            w = w / w.sum()
        note = ""
        if e.btc_filter and "BTC" in coins:
            b = coins.index("BTC")
            if score[b] < e.btc_filter_min_score:
                alts = np.arange(n) != b
                if w[alts].any():
                    note = f" | BTC filter: altcoins off (BTC score {score[b]:.0%})"
                w[alts] = 0.0
        parts = [f"{c} {s:.0%}" + (f"x{k:.2f}" if e.target_vol else "") for c, s, k in zip(coins, score, scale)]
        return w, "trend: " + ", ".join(parts) + note


def needs_rebalance(target: np.ndarray, current: np.ndarray, threshold: float) -> bool:
    """Should orders be placed? Yes if a position is further than the threshold
    from its target, or if everything must be sold (target at zero)."""
    if np.max(np.abs(target - current)) > threshold:
        return True
    return bool((target == 0).all() and current.sum() > 0.01)
