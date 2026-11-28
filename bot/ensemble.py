"""
Stratégie "ensemble de tendances" avec positions partielles.

Plus fine que le tout-ou-rien (100 % BTC ou 100 % EUR) :

1. Pour chaque crypto, on regarde sa tendance sur PLUSIEURS durées
   (par défaut 10, 20, 50 et 100 jours). Chaque durée vote :
   1 si le prix est au-dessus de sa moyenne, 0 sinon.
   Score = moyenne des votes -> 0 %, 25 %, 50 %, 75 % ou 100 %.
   Résultat : le bot entre et sort PROGRESSIVEMENT au lieu de tout jouer sur
   un seul seuil. Une fausse alerte sur une durée ne coûte qu'un quart.

2. Ajustement à la volatilité (optionnel) : quand une crypto devient très
   agitée, on en détient moins. On vise une volatilité annuelle cible
   (ex. 60 %) ; si la crypto bouge à 120 %, on n'en garde que la moitié.

3. Le budget est partagé à parts égales entre les cryptos du panier.
   Poids cible d'une crypto = (1 / nb cryptos) x score x ajustement volatilité.
   Le reste est en EUR.

4. Pour ne pas payer des frais pour rien, on ne rééquilibre que si l'écart
   entre la position actuelle et la cible dépasse un seuil (ex. 15 %).

Comme JumpStrategy, ce module ne parle jamais à Kraken.
"""

import numpy as np

from bot.config import Config


class EnsembleStrategy:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        e = cfg.ensemble
        self.horizons_h = np.array([d * 24 for d in e.horizons_days], dtype=float)
        self.ema: np.ndarray | None = None  # (nb horizons, nb cryptos) sur log(prix)
        self.var: np.ndarray | None = None  # variance lissée des rendements par bougie
        self.prev_logp: np.ndarray | None = None
        self.hours_seen = 0.0
        self.is_decision_bar = True

    # ------------------------------------------------------------------
    def _alphas(self, bar_hours: float) -> np.ndarray:
        n = np.maximum(1.0, self.horizons_h / bar_hours)
        return (2 / (n + 1))[:, None]

    def on_bar(self, closes: np.ndarray, bar_open_time=None, bar_hours: float | None = None) -> None:
        """Une bougie clôturée. bar_hours permet d'échauffer avec des bougies 4 h."""
        bh = bar_hours or self.cfg.bar_hours
        logp = np.log(np.asarray(closes, dtype=float))
        if self.ema is None:
            self.ema = np.tile(logp, (len(self.horizons_h), 1))
            self.var = np.full(len(logp), np.nan)
        else:
            self.ema += self._alphas(bh) * (logp - self.ema)
            # Volatilité : variance lissée sur ~30 jours, ramenée à l'heure.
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

    # ------------------------------------------------------------------
    def target_weights(self) -> tuple[np.ndarray, str]:
        """Poids cible de chaque crypto (somme <= 1, le reste en EUR)."""
        e = self.cfg.ensemble
        coins = self.cfg.coins
        n = len(coins)
        votes = self.prev_logp[None, :] > self.ema * 1  # (horizons, cryptos)
        votes = votes & (self.prev_logp[None, :] - self.ema > e.buffer)
        score = votes.mean(axis=0)

        scale = np.ones(n)
        if e.target_vol:
            ann_vol = np.sqrt(self.var * 24 * 365)
            scale = np.clip(e.target_vol / np.maximum(ann_vol, 1e-9), 0, 1)

        w = score * scale / n
        parts = [f"{c} {s:.0%}" + (f"×{k:.2f}" if e.target_vol else "") for c, s, k in zip(coins, score, scale)]
        return w, "tendance : " + ", ".join(parts)
