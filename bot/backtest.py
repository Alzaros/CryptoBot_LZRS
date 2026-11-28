"""
Backtest : rejoue la stratégie sur l'historique, bougie par bougie.

Règles pour que le résultat soit honnête :
  - La décision est prise à la CLÔTURE d'une bougie, avec seulement les
    données connues à ce moment-là.
  - L'ordre est exécuté à l'OUVERTURE de la bougie suivante (pas au prix qui
    a servi à décider : ce serait tricher).
  - Chaque ordre paie les frais Kraken + un glissement de prix.
  - On compare toujours avec deux références simples : garder du BTC, et
    garder un panier équipondéré de toutes les cryptos.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.config import Config
from bot.strategy import CASH, JumpStrategy


@dataclass
class Trade:
    time: pd.Timestamp
    side: str  # "buy" ou "sell"
    coin: str
    price: float
    value_eur: float  # valeur échangée, avant frais
    reason: str


@dataclass
class BacktestResult:
    equity: pd.Series  # valeur du portefeuille à chaque bougie
    trades: list[Trade] = field(default_factory=list)
    benchmarks: dict[str, pd.Series] = field(default_factory=dict)
    halted_at: pd.Timestamp | None = None  # date de déclenchement du garde-fou
    cash_share: float = 0.0  # part du temps passée en EUR (mode refuge)

    # --- Statistiques ---------------------------------------------------
    @staticmethod
    def _stats(curve: pd.Series) -> dict:
        years = (curve.index[-1] - curve.index[0]).total_seconds() / (365.25 * 86400)
        total = curve.iloc[-1] / curve.iloc[0] - 1
        cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else float("nan")
        drawdown = (curve / curve.cummax() - 1).min()
        return {"rendement": total, "par_an": cagr, "pire_baisse": drawdown}

    def summary(self) -> str:
        lines = []
        start, end = self.equity.index[0], self.equity.index[-1]
        lines.append(f"Période : {start:%Y-%m-%d} -> {end:%Y-%m-%d}")
        lines.append(f"Capital : {self.equity.iloc[0]:.2f} -> {self.equity.iloc[-1]:.2f}")
        lines.append(f"Ordres passés : {len(self.trades)}  |  temps passé en EUR : {self.cash_share:.0%}")
        kinds = {}
        for t in self.trades:
            k = t.reason.split(" :")[0].split(" ")[0]  # "saut", "mode", "entrée", "garde-fou"
            kinds[k] = kinds.get(k, 0) + 1
        if kinds:
            lines.append("Ordres par motif : " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())))
        if self.halted_at is not None:
            lines.append(f"⚠️ Garde-fou déclenché le {self.halted_at:%Y-%m-%d %H:%M}")
        lines.append("")
        lines.append(f"{'':<22}{'Rendement':>11}{'Par an':>10}{'Pire baisse':>13}")
        rows = {"Stratégie": self.equity, **self.benchmarks}
        for name, curve in rows.items():
            st = self._stats(curve)
            lines.append(
                f"{name:<22}{st['rendement']:>+11.1%}{st['par_an']:>+10.1%}{st['pire_baisse']:>+13.1%}"
            )
        return "\n".join(lines)

    def yearly(self) -> pd.DataFrame:
        """Rendement de chaque année civile, pour la stratégie et les références."""
        curves = pd.DataFrame({"Stratégie": self.equity, **self.benchmarks})
        last = curves.groupby(curves.index.year).last()
        first_value = curves.iloc[0]
        prev = last.shift(1)
        prev.iloc[0] = first_value
        return last / prev - 1

    def stats(self) -> dict:
        st = self._stats(self.equity)
        st["ordres"] = len(self.trades)
        st["temps_eur"] = self.cash_share
        return st


def run_backtest(cfg: Config, opens: pd.DataFrame, closes: pd.DataFrame) -> BacktestResult:
    """Lance le backtest.

    opens / closes : tableaux (une ligne par bougie, une colonne par crypto,
                     colonnes dans l'ordre de cfg.coins), index = dates.
    """
    coins = cfg.coins
    if list(closes.columns) != coins or list(opens.columns) != coins:
        raise ValueError("les colonnes doivent correspondre exactement à cfg.coins")
    if len(closes) < 3:
        raise ValueError("pas assez de bougies")

    o = opens.to_numpy(dtype=float)
    c = closes.to_numpy(dtype=float)
    times = closes.index
    keep = 1 - cfg.costs.fee_rate - cfg.costs.slippage  # fraction conservée après un ordre

    strat = JumpStrategy(cfg)
    cash = cfg.backtest.initial_capital
    holding: int | None = CASH
    qty = 0.0  # quantité de la crypto détenue
    bars_since_trade = np.inf
    peak = cash
    halted_at = None
    trades: list[Trade] = []
    equity = np.empty(len(c))
    bars_in_cash = 0

    for t in range(len(c)):
        # Valeur du portefeuille à la clôture de la bougie t.
        value = cash if holding is CASH else qty * c[t, holding]
        equity[t] = value
        bars_in_cash += holding is CASH
        peak = max(peak, value)

        if t == len(c) - 1 or halted_at is not None:
            continue  # dernière bougie, ou bot arrêté : plus d'ordres

        strat.on_bar(c[t], times[t])
        bars_since_trade += 1

        # Garde-fou : trop de pertes depuis le plus haut -> tout en EUR et arrêt.
        if value < peak * (1 - cfg.risk.max_drawdown):
            target, reason = CASH, f"garde-fou : baisse de {value / peak - 1:.1%} depuis le plus haut"
            halted_at = times[t]
        else:
            d = strat.decide(holding, bars_since_trade)
            target, reason = d.target, d.reason

        if target == holding:
            continue

        # Exécution à l'ouverture de la bougie suivante.
        fill_time = times[t + 1]
        if holding is not CASH and target is not CASH and strat.is_direct(holding, target):
            # Échange direct (ex. SOL -> BTC) : un seul ordre.
            gross = qty * o[t + 1, holding]
            trades.append(Trade(fill_time, "swap", f"{coins[holding]}>{coins[target]}", o[t + 1, target], gross, reason))
            qty = gross * (1 - strat.cost_direct) / o[t + 1, target]
            holding, bars_since_trade = target, 0
            continue
        if holding is not CASH:
            price = o[t + 1, holding]
            gross = qty * price
            cash = gross * keep
            trades.append(Trade(fill_time, "sell", coins[holding], price, gross, reason))
            qty, holding = 0.0, CASH
        if target is not CASH:
            price = o[t + 1, target]
            trades.append(Trade(fill_time, "buy", coins[target], price, cash, reason))
            qty = cash * keep / price
            cash, holding = 0.0, target
        bars_since_trade = 0

    result = BacktestResult(
        pd.Series(equity, index=times), trades, halted_at=halted_at, cash_share=bars_in_cash / len(c)
    )

    # Références : acheter au début et ne plus toucher (un seul ordre payé).
    cap = cfg.backtest.initial_capital
    first_buy = o[1] if len(o) > 1 else c[0]
    if "BTC" in coins:
        i = coins.index("BTC")
        result.benchmarks["Garder du BTC"] = pd.Series(cap * keep * c[:, i] / first_buy[i], index=times)
    basket = (c / first_buy).mean(axis=1) * cap * keep
    result.benchmarks["Garder le panier"] = pd.Series(basket, index=times)
    return result


def run_backtest_weights(cfg: Config, opens: pd.DataFrame, closes: pd.DataFrame) -> BacktestResult:
    """Backtest de la stratégie "ensemble" (positions partielles dans plusieurs cryptos).

    Mêmes règles d'honnêteté : décision à la clôture, exécution à l'ouverture
    suivante, frais + glissement sur chaque montant échangé.
    """
    from bot.ensemble import EnsembleStrategy

    coins = cfg.coins
    if list(closes.columns) != coins or list(opens.columns) != coins:
        raise ValueError("les colonnes doivent correspondre exactement à cfg.coins")
    o = opens.to_numpy(dtype=float)
    c = closes.to_numpy(dtype=float)
    times = closes.index
    cost = cfg.costs.fee_rate + cfg.costs.slippage
    thr = cfg.ensemble.rebalance_threshold
    if thr >= 1 / len(coins):
        import warnings

        warnings.warn(
            f"rebalance_threshold={thr} >= 1/{len(coins)} : aucune crypto ne peut dépasser "
            f"{1 / len(coins):.0%} du portefeuille, le bot ne passera jamais d'ordre",
            stacklevel=2,
        )

    strat = EnsembleStrategy(cfg)
    cash = cfg.backtest.initial_capital
    qty = np.zeros(len(coins))
    peak = cash
    halted_at = None
    trades: list[Trade] = []
    equity = np.empty(len(c))
    cash_weight_sum = 0.0

    for t in range(len(c)):
        value = cash + float(qty @ c[t])
        equity[t] = value
        peak = max(peak, value)
        cash_weight_sum += cash / value if value > 0 else 1.0
        if t == len(c) - 1 or halted_at is not None:
            continue

        strat.on_bar(c[t], times[t])
        if value < peak * (1 - cfg.risk.max_drawdown):
            target, reason = np.zeros(len(coins)), f"garde-fou : baisse de {value / peak - 1:.1%} depuis le plus haut"
            halted_at = times[t]
        elif strat.ready and strat.is_decision_bar:
            target, reason = strat.target_weights()
        else:
            continue

        current = qty * c[t] / value
        # Rééquilibrer seulement si l'écart est significatif (ou s'il faut tout vendre).
        if np.max(np.abs(target - current)) <= thr and not (halted_at is not None or (target == 0).all() and current.sum() > 0):
            continue

        # Exécution à l'ouverture suivante : d'abord les ventes, puis les achats.
        price = o[t + 1]
        value_open = cash + float(qty @ price)
        delta_val = target * value_open - qty * price
        for i in np.argsort(delta_val):  # ventes (négatives) d'abord
            dv = delta_val[i]
            if abs(dv) < 1e-9 or (dv > 0 and cash <= 0):
                continue
            if dv < 0:
                q = min(qty[i], -dv / price[i])
                qty[i] -= q
                cash += q * price[i] * (1 - cost)
                trades.append(Trade(times[t + 1], "sell", coins[i], price[i], q * price[i], reason))
            else:
                spend = min(dv, cash)
                qty[i] += spend * (1 - cost) / price[i]
                cash -= spend
                trades.append(Trade(times[t + 1], "buy", coins[i], price[i], spend, reason))

    result = BacktestResult(
        pd.Series(equity, index=times), trades, halted_at=halted_at, cash_share=cash_weight_sum / len(c)
    )
    keep = 1 - cost
    cap = cfg.backtest.initial_capital
    first_buy = o[1]
    if "BTC" in coins:
        i = coins.index("BTC")
        result.benchmarks["Garder du BTC"] = pd.Series(cap * keep * c[:, i] / first_buy[i], index=times)
    result.benchmarks["Garder le panier"] = pd.Series((c / first_buy).mean(axis=1) * cap * keep, index=times)
    return result


def backtest(cfg: Config, opens: pd.DataFrame, closes: pd.DataFrame) -> BacktestResult:
    """Lance le bon backtest selon cfg.strategy_type."""
    if cfg.strategy_type == "ensemble":
        return run_backtest_weights(cfg, opens, closes)
    return run_backtest(cfg, opens, closes)
