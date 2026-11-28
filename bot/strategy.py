"""
Stratégie de saut entre cryptos ("coin jumping").

L'idée en une phrase : on détient toujours UNE crypto du panier (ou des EUR en
mode refuge), et on saute vers une autre crypto quand celle-ci est devenue
nettement "bon marché" par rapport à celle qu'on détient.

Comment on mesure "bon marché" :
  Pour chaque crypto, on calcule une moyenne mobile (EMA) de son prix. On
  regarde ensuite l'écart entre le prix actuel et cette moyenne :
      ecart = log(prix) - moyenne(log(prix))
  Un écart de +0.03 veut dire "environ 3 % au-dessus de son prix habituel".

  Si on détient la crypto H et qu'une crypto C a un écart bien plus bas,
  alors C est bon marché PAR RAPPORT à H. On vend H, on achète C. Si ensuite
  les prix reviennent vers leur moyenne (ce qui arrive souvent entre cryptos
  qui bougent ensemble), on récupère plus de valeur.

  On ne saute que si l'avantage dépasse les frais (deux ordres : H -> EUR -> C)
  plus une marge de sécurité.

Ce module ne parle jamais à Kraken : il reçoit des prix et rend une décision.
Le MÊME code sert au backtest et au bot en direct, pour que les résultats du
backtest correspondent vraiment à ce que fera le bot.
"""

from dataclasses import dataclass

import numpy as np

from bot.config import Config

# Valeur spéciale pour "on détient des EUR, pas de crypto".
CASH = None


@dataclass
class Decision:
    target: int | None  # indice de la crypto à détenir, ou CASH (None) pour les EUR
    reason: str  # explication lisible (envoyée sur Telegram)


class JumpStrategy:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        s = cfg.strategy
        if s.safe_reenter_above >= s.safe_exit_below:
            raise ValueError("safe_reenter_above doit être plus petit que safe_exit_below")

        # Conversion des durées en nombre de bougies.
        bars = lambda hours: max(1.0, hours / cfg.bar_hours)
        self.short_bars = bars(s.ratio_ema_hours)
        self.long_bars = bars(s.market_ema_hours)
        self.min_hold_bars = s.min_hold_hours / cfg.bar_hours

        # Coefficients de lissage des moyennes exponentielles.
        self.alpha_short = 2 / (self.short_bars + 1)
        self.alpha_long = 2 / (self.long_bars + 1)

        # Nombre de bougies à voir avant de faire confiance aux moyennes.
        longest = max(self.short_bars, self.long_bars if s.safe_mode else 0)
        self.warmup_bars = int(longest)

        # Coût d'un ordre (frais + glissement), en fraction.
        self.cost_per_order = cfg.costs.fee_rate + cfg.costs.slippage
        self.cost_direct = cfg.costs.fee_rate + cfg.costs.direct_slippage
        self.direct = {c.upper() for c in cfg.costs.direct_pairs}

        # État interne (mis à jour à chaque bougie).
        self.ema_short: np.ndarray | None = None
        self.ema_long: np.ndarray | None = None
        self.bars_seen = 0
        self.in_safe_mode = False
        self.uptrend: np.ndarray | None = None  # feu vert par crypto (safe_scope="coin")
        self.last_dev: np.ndarray | None = None  # écarts de la dernière bougie (pour les logs)

    # ------------------------------------------------------------------
    # Mise à jour des indicateurs
    # ------------------------------------------------------------------
    def on_bar(self, closes: np.ndarray, bar_open_time=None) -> None:
        """À appeler une fois par bougie CLÔTURÉE, avec les prix de clôture
        de toutes les cryptos du panier (dans l'ordre de cfg.coins)."""
        logp = np.log(np.asarray(closes, dtype=float))
        if self.ema_short is None:
            self.ema_short = logp.copy()
            self.ema_long = logp.copy()
        else:
            self.ema_short += self.alpha_short * (logp - self.ema_short)
            self.ema_long += self.alpha_long * (logp - self.ema_long)
        self.bars_seen += 1
        # Est-ce une bougie de décision ? On regarde l'heure de CLÔTURE de la bougie.
        every = self.cfg.strategy.decision_every_hours
        if bar_open_time is None or every <= self.cfg.bar_hours:
            self.is_decision_bar = True
        else:
            close_ts = bar_open_time.timestamp() + self.cfg.bar_hours * 3600
            self.is_decision_bar = round(close_ts) % round(every * 3600) == 0
        self._logp = logp

    def seed(self, closes: np.ndarray, bar_hours: float) -> None:
        """Échauffe les moyennes avec des bougies d'une AUTRE durée (ex. 4 h).

        Kraken ne donne que 720 bougies : en 30 min ça ne fait que 15 jours,
        trop peu pour une moyenne sur 50 jours. Au démarrage du bot, on
        échauffe donc avec des bougies 4 h (720 x 4 h = 120 jours), en
        adaptant le lissage à leur durée, puis on continue en 30 min.
        """
        logp = np.log(np.asarray(closes, dtype=float))
        if self.ema_short is None:
            self.ema_short, self.ema_long = logp.copy(), logp.copy()
        else:
            s = self.cfg.strategy
            a_short = 2 / (max(1.0, s.ratio_ema_hours / bar_hours) + 1)
            a_long = 2 / (max(1.0, s.market_ema_hours / bar_hours) + 1)
            self.ema_short += a_short * (logp - self.ema_short)
            self.ema_long += a_long * (logp - self.ema_long)
        self.bars_seen += bar_hours / self.cfg.bar_hours
        self._logp = logp

    # --- Sauvegarde / reprise (pour redémarrer le bot sans tout recalculer) ---
    def to_state(self) -> dict:
        arr = lambda a: None if a is None else [float(x) for x in a]
        return {
            "ema_short": arr(self.ema_short), "ema_long": arr(self.ema_long),
            "bars_seen": self.bars_seen, "in_safe_mode": self.in_safe_mode,
            "uptrend": None if self.uptrend is None else [bool(x) for x in self.uptrend],
        }

    def load_state(self, d: dict) -> None:
        arr = lambda a: None if a is None else np.array(a, dtype=float)
        self.ema_short, self.ema_long = arr(d.get("ema_short")), arr(d.get("ema_long"))
        self.bars_seen = d.get("bars_seen", 0)
        self.in_safe_mode = d.get("in_safe_mode", False)
        up = d.get("uptrend")
        self.uptrend = None if up is None else np.array(up, dtype=bool)
        if self.ema_short is not None:
            self._logp = self.ema_short.copy()

    @property
    def ready(self) -> bool:
        return self.bars_seen >= self.warmup_bars

    # ------------------------------------------------------------------
    # Décision
    # ------------------------------------------------------------------
    def decide(self, holding: int | None, bars_since_trade: float) -> Decision:
        """Que faut-il détenir maintenant ?

        holding          : ce qu'on détient (indice de crypto, ou CASH)
        bars_since_trade : bougies écoulées depuis le dernier ordre
        """
        coins = self.cfg.coins
        s = self.cfg.strategy

        if self.ema_short is None or not self.ready:
            return Decision(holding, f"échauffement des indicateurs ({self.bars_seen}/{self.warmup_bars})")
        if not getattr(self, "is_decision_bar", True):
            return Decision(holding, "pas une heure de décision")

        dev = self._logp - self.ema_short  # écart de chaque crypto à son prix habituel
        self.last_dev = dev

        # Attrait de chaque crypto selon le mode choisi :
        #  reversion -> plus elle est sous son prix habituel, plus elle attire
        #  momentum  -> plus elle est au-dessus, plus elle attire
        appeal = -dev if s.mode == "reversion" else dev
        label = "la moins chère" if s.mode == "reversion" else "la plus forte"
        eligible = np.ones(len(coins), dtype=bool)  # cryptos qu'on a le droit de détenir

        # --- 1. Mode refuge ---------------------------------------------
        if s.safe_mode:
            long_dev = self._logp - self.ema_long  # écart de chaque crypto à sa tendance longue
            if s.safe_scope == "basket":
                market_dev = float(np.mean(long_dev))
                if not self.in_safe_mode and market_dev < -s.safe_exit_below:
                    self.in_safe_mode = True
                elif self.in_safe_mode and market_dev > -s.safe_reenter_above:
                    self.in_safe_mode = False
                if self.in_safe_mode:
                    return Decision(CASH, f"mode refuge : marché {market_dev:+.1%} sous sa tendance longue")
            else:
                # Feu vert / rouge par crypto, avec hystérésis.
                if self.uptrend is None:
                    self.uptrend = long_dev > -s.safe_reenter_above
                self.uptrend = np.where(
                    self.uptrend, long_dev >= -s.safe_exit_below, long_dev > -s.safe_reenter_above
                )
                eligible = self.uptrend.copy()
                if not eligible.any():
                    return Decision(CASH, "mode refuge : aucune crypto en tendance haussière")
                if holding is not CASH and not eligible[holding]:
                    return Decision(
                        CASH, f"mode refuge : {coins[holding]} {long_dev[holding]:+.1%} sous sa tendance longue"
                    )

        appeal = np.where(eligible, appeal, -np.inf)

        # --- 2. En EUR : acheter la crypto la plus attirante ---------------
        if holding is CASH:
            best = int(np.argmax(appeal))
            return Decision(best, f"entrée sur {coins[best]} (écart {dev[best]:+.1%}, {label} du panier)")

        # --- 3. Trop tôt depuis le dernier saut ? ----------------------
        if bars_since_trade < self.min_hold_bars:
            return Decision(holding, "délai minimum entre deux sauts")

        # --- 4. Chercher un meilleur candidat --------------------------
        # avantage[c] > 0 : la crypto c est plus attirante que celle qu'on détient.
        advantage = appeal - appeal[holding]
        advantage[holding] = -np.inf
        if not np.isfinite(advantage).any():  # aucun autre candidat
            return Decision(holding, f"on garde {coins[holding]} (pas d'autre candidat)")
        # Coût de chaque saut possible : 1 ordre si paire directe, sinon 2.
        cost = np.array([self.jump_cost(holding, c) for c in range(len(coins))])
        best = int(np.argmax(advantage - cost))
        needed = cost[best] + s.jump_margin

        if advantage[best] > needed:
            return Decision(
                best,
                f"saut {coins[holding]} -> {coins[best]} : avantage {advantage[best]:.2%} "
                f"> seuil {needed:.2%}",
            )
        return Decision(holding, f"on garde {coins[holding]} (meilleur avantage {advantage[best]:.2%} < {needed:.2%})")

    def is_direct(self, a: int, b: int) -> bool:
        """Existe-t-il une paire directe entre les cryptos a et b ?"""
        coins = self.cfg.coins
        return coins[a] in self.direct or coins[b] in self.direct

    def jump_cost(self, a: int, b: int) -> float:
        return self.cost_direct if self.is_direct(a, b) else 2 * self.cost_per_order
