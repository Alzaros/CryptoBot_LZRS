"""
Configuration du bot.

Tous les réglages vivent dans un fichier YAML (config.yaml). Ce module le lit
et vérifie chaque valeur grâce à pydantic : une faute de frappe ou une valeur
absurde provoque une erreur claire au démarrage, plutôt qu'un bug silencieux.

Les secrets (clés Kraken, token Telegram) ne sont PAS ici : ils restent dans
le fichier .env, qui n'est jamais commité.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class StrategyConfig(BaseModel):
    """Réglages de la stratégie de saut entre cryptos."""

    # Durée (en heures) de la moyenne mobile qui sert de "prix normal" à chaque
    # crypto. Une crypto au-dessus de sa moyenne est "chère", en dessous "bon marché".
    ratio_ema_hours: float = Field(72, gt=0)

    # Avantage minimum (en plus des frais) pour accepter un saut.
    # 0.01 = la crypto visée doit être au moins 1 % plus "bon marché" que celle
    # qu'on détient, une fois les frais payés.
    jump_margin: float = Field(0.01, ge=0)

    # Façon de choisir la crypto :
    #  - "reversion" : on saute vers la crypto la plus EN DESSOUS de son prix
    #    habituel, en pariant qu'elle va remonter (esprit binance-trade-bot).
    #  - "momentum"  : on saute vers la crypto la plus AU-DESSUS de son prix
    #    habituel, en pariant que sa hausse va continuer.
    mode: Literal["reversion", "momentum"] = "reversion"

    # Fréquence des décisions (heures). 24 = une fois par jour, à la clôture
    # quotidienne (minuit UTC). Entre deux décisions, le bot ne fait rien...
    # sauf le garde-fou de perte max, vérifié à chaque bougie (30 min).
    # Décider moins souvent évite de réagir au "bruit" des prix.
    decision_every_hours: float = Field(0.5, gt=0)

    # Durée minimale (heures) entre deux sauts, pour éviter de brûler des frais.
    min_hold_hours: float = Field(2, ge=0)

    # --- Mode refuge : repasser en EUR quand tout le marché chute ---
    safe_mode: bool = True
    # Portée du mode refuge :
    #  - "basket" : on regarde la moyenne de tout le panier ; s'il chute, tout en EUR.
    #  - "coin"   : chaque crypto a son propre feu vert / feu rouge selon SA tendance.
    #    On ne détient qu'une crypto au feu vert ; aucune au vert -> EUR.
    safe_scope: Literal["basket", "coin"] = "basket"
    # Moyenne longue (heures) utilisée pour juger la tendance du marché.
    market_ema_hours: float = Field(240, gt=0)
    # On passe en EUR si le marché est en moyenne X % sous sa moyenne longue...
    safe_exit_below: float = Field(0.05, gt=0)
    # ... et on revient quand il repasse au-dessus de -Y % (Y < X : hystérésis,
    # pour ne pas faire des allers-retours en boucle autour du seuil).
    safe_reenter_above: float = Field(0.0)


class EnsembleConfig(BaseModel):
    """Réglages de la stratégie "ensemble de tendances" (bot/ensemble.py)."""

    # Durées (en jours) sur lesquelles on juge la tendance. Chacune vote.
    horizons_days: list[float] = [10, 20, 50, 100]
    # Le prix doit être au moins X au-dessus de la moyenne pour voter "oui".
    buffer: float = Field(0.0, ge=0)
    # Volatilité annuelle visée (0.6 = 60 %). None = pas d'ajustement.
    target_vol: float | None = Field(None, gt=0)
    # Rééquilibrer seulement si une position s'écarte de sa cible de plus de X
    # (en part du portefeuille). 0.15 = 15 %.
    # ATTENTION : chaque crypto pèse au plus 1/nb_cryptos (25 % avec 4 cryptos),
    # donc ce seuil doit rester plus petit que 1/nb_cryptos.
    rebalance_threshold: float = Field(0.15, gt=0, le=1)
    # Fréquence des décisions (heures). Le garde-fou reste vérifié à 30 min.
    decision_every_hours: float = Field(4, gt=0)


class RiskConfig(BaseModel):
    """Garde-fous."""

    # Si le portefeuille perd ce pourcentage depuis son plus haut, le bot vend
    # tout en EUR et s'arrête. 0.30 = -30 %.
    max_drawdown: float = Field(0.30, gt=0, lt=1)


class CostConfig(BaseModel):
    """Coûts de transaction (par ordre)."""

    # Frais Kraken par ordre. 0.004 = 0,40 % (taker, petit volume).
    fee_rate: float = Field(0.004, ge=0, lt=0.05)
    # Écart estimé entre le prix vu et le prix obtenu. 0.001 = 0,10 %.
    slippage: float = Field(0.001, ge=0, lt=0.05)
    # Cryptos qui servent de "monnaie" pour des paires directes sur Kraken
    # (ex. [BTC] : SOL/BTC, XRP/BTC, ETH/BTC...). Un saut SOL -> BTC ou
    # BTC -> XRP coûte alors UN seul ordre au lieu de deux (vente en EUR puis
    # achat). Un saut SOL -> XRP passe toujours par deux ordres.
    # Vérifie les paires disponibles avec : python -m scripts.check_pairs
    direct_pairs: list[str] = []
    # Glissement sur ces paires directes (moins liquides que les paires EUR).
    direct_slippage: float = Field(0.002, ge=0, lt=0.05)


class BacktestConfig(BaseModel):
    initial_capital: float = Field(200, gt=0)


class Config(BaseModel):
    """Configuration complète."""

    coins: list[str]
    quote: str = "EUR"
    timeframe: str = "30m"
    # Quelle stratégie : "jump" (saut entre cryptos / suivi de tendance tout-ou-rien)
    # ou "ensemble" (tendance multi-durées avec positions partielles).
    strategy_type: Literal["jump", "ensemble"] = "jump"
    strategy: StrategyConfig = StrategyConfig()
    ensemble: EnsembleConfig = EnsembleConfig()
    risk: RiskConfig = RiskConfig()
    costs: CostConfig = CostConfig()
    backtest: BacktestConfig = BacktestConfig()

    @field_validator("coins")
    @classmethod
    def _at_least_two(cls, v: list[str]) -> list[str]:
        if len(v) < 1:
            raise ValueError("il faut au moins une crypto")
        if len(set(v)) != len(v):
            raise ValueError("une crypto est listée deux fois")
        return [c.upper() for c in v]

    @property
    def bar_hours(self) -> float:
        """Durée d'une bougie en heures (ex. '30m' -> 0.5)."""
        return timeframe_to_hours(self.timeframe)


def timeframe_to_hours(tf: str) -> float:
    units = {"m": 1 / 60, "h": 1, "d": 24}
    try:
        return float(tf[:-1]) * units[tf[-1]]
    except (KeyError, ValueError):
        raise ValueError(f"timeframe inconnu : {tf!r} (exemples valides : 30m, 1h, 4h, 1d)")


def load_config(path: str | Path = "config.yaml") -> Config:
    """Lit et valide le fichier de configuration."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config(**raw)
