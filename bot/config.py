"""
Bot configuration.

All settings live in a YAML file (config.yaml). This module reads it and
validates every value with pydantic: a typo or an absurd value raises a clear
error at startup instead of causing a silent bug.

Secrets (Kraken keys, Telegram token) are NOT here: they live in the .env
file, which is never committed.
"""

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class StrategyConfig(BaseModel):
    """Settings of the "jump" strategy (bot/strategy.py)."""

    # Length (hours) of the moving average used as each coin's "normal price".
    # A coin above its average is "expensive", below it is "cheap".
    ratio_ema_hours: float = Field(72, gt=0)

    # Minimum advantage (on top of fees) required to jump.
    # 0.01 = the target coin must be at least 1% more attractive than the one
    # held, after fees.
    jump_margin: float = Field(0.01, ge=0)

    # How the next coin is picked:
    #  - "reversion": jump to the coin furthest BELOW its normal price, betting
    #    on a rebound (binance-trade-bot style).
    #  - "momentum": jump to the coin furthest ABOVE its normal price, betting
    #    the move continues.
    mode: Literal["reversion", "momentum"] = "reversion"

    # Decision frequency (hours). 24 = once a day, at the daily close
    # (midnight UTC). Between decisions the bot does nothing, except the
    # drawdown guard, which is checked on every bar (30 min).
    # Deciding less often avoids reacting to price noise.
    decision_every_hours: float = Field(0.5, gt=0)

    # Minimum time (hours) between two jumps, to avoid burning fees.
    min_hold_hours: float = Field(2, ge=0)

    # --- Safe mode: move to EUR when the trend turns down ---
    safe_mode: bool = True
    # Scope of the safe mode:
    #  - "basket": look at the average of the whole basket; if it drops, all to EUR.
    #  - "coin": each coin has its own green / red light based on ITS trend.
    #    Only green-light coins can be held; none green -> EUR.
    safe_scope: Literal["basket", "coin"] = "basket"
    # Long moving average (hours) used to judge the trend.
    market_ema_hours: float = Field(240, gt=0)
    # Go to EUR when price is X% below its long average...
    safe_exit_below: float = Field(0.05, gt=0)
    # ... and come back when it is back above -Y% (Y < X: hysteresis, so the
    # bot doesn't flip back and forth around a single threshold).
    # A negative value means "Y% ABOVE the average".
    safe_reenter_above: float = Field(0.0)


class EnsembleConfig(BaseModel):
    """Settings of the "ensemble" trend strategy (bot/ensemble.py)."""

    # Lengths (days) over which the trend is judged. Each one votes.
    horizons_days: list[float] = [10, 20, 50, 100]
    # Price must be at least X above its average to vote "yes".
    buffer: float = Field(0.0, ge=0)
    # Target annual volatility (0.6 = 60%). None = no adjustment.
    target_vol: float | None = Field(None, gt=0)
    # Only rebalance when a position is more than X away from its target
    # (as a share of the portfolio). 0.15 = 15%.
    # WARNING: each coin weighs at most exposure/n_coins (25% with 4 coins and
    # exposure 1), so this threshold must stay below that.
    rebalance_threshold: float = Field(0.15, gt=0, le=1)
    # Decision frequency (hours). The drawdown guard is still checked every bar.
    decision_every_hours: float = Field(4, gt=0)
    # BTC filter for altcoins: only hold non-BTC coins when BTC's own trend
    # score is at least btc_filter_min_score (altcoins usually fall harder
    # than BTC). Off by default: enable only after a backtest confirms it.
    btc_filter: bool = False
    btc_filter_min_score: float = Field(0.5, ge=0, le=1)
    # Position multiplier: every target weight is multiplied by this (2 = each
    # coin can reach 2/n_coins of the portfolio), using cash that would
    # otherwise sit idle. The total is scaled back to 100% when it exceeds it
    # (no leverage, no borrowing).
    exposure: float = Field(1.0, gt=0)


class RotationConfig(BaseModel):
    """Settings of the "rotation" momentum strategy (bot/rotation.py)."""

    # Strength measured over these lengths (days): price vs its average.
    lookback_days: list[float] = [30, 90]
    # Number of coins held at the same time (equal weights).
    top_n: int = Field(3, ge=1)
    # Long-term trend filter (days). None = no filter.
    trend_days: float | None = Field(100, gt=0)
    # Required margin above the long-term trend.
    trend_buffer: float = Field(0.0, ge=0)
    # Target annual volatility. None = no adjustment.
    target_vol: float | None = Field(None, gt=0)
    # Minimum gap (share of portfolio) to rebalance. Must stay below 1/top_n.
    rebalance_threshold: float = Field(0.1, gt=0, le=1)
    # Decision frequency (hours). 168 = once a week.
    decision_every_hours: float = Field(168, gt=0)
    # Trailing stop: sell a held coin if it falls this much from its highest
    # close since it was bought (0.20 = -20%). It stays out until the next
    # scheduled decision. None = no stop.
    trailing_stop: float | None = Field(None, gt=0, lt=1)


class RiskConfig(BaseModel):
    """Safety limits."""

    # If the portfolio falls this much from its peak, the bot sells everything
    # to the cash asset (routing.cash) and stops. 0.30 = -30%.
    max_drawdown: float = Field(0.30, gt=0, lt=1)
    # Per-coin emergency exit, checked every bar: sell a held coin if it falls
    # this much from its highest close of the last emergency_window_hours,
    # then block it for emergency_cooldown_hours. None = off.
    emergency_drop: float | None = Field(None, gt=0, lt=1)
    emergency_window_hours: float = Field(24, gt=0)
    emergency_cooldown_hours: float = Field(72, ge=0)


class CostConfig(BaseModel):
    """Transaction costs (per order)."""

    # Kraken fee per order. 0.004 = 0.40%: Kraken Pro tier 1 MAKER fee (limit
    # orders). Taker (market orders) is 0.80% (kraken.com/pro/fees, Nov 2026).
    fee_rate: float = Field(0.004, ge=0, lt=0.05)
    # Expected gap between the price seen and the price obtained. 0.001 = 0.10%.
    slippage: float = Field(0.001, ge=0, lt=0.05)
    # Coins used as quote currency for direct pairs on Kraken
    # (e.g. [BTC]: SOL/BTC, XRP/BTC, ETH/BTC...). A jump SOL -> BTC or
    # BTC -> XRP then costs ONE order instead of two (sell to EUR, then buy).
    # A jump SOL -> XRP still takes two orders.
    # Check available pairs with: python -m scripts.check_pairs
    direct_pairs: list[str] = []
    # Slippage on those direct pairs (less liquid than EUR pairs). Also used
    # for every crypto/crypto pair by bot/routing.py.
    direct_slippage: float = Field(0.002, ge=0, lt=0.05)
    # Measured slippage of specific pairs ({"TRX/BTC": 0.003}), which wins
    # over slippage / direct_slippage. Fill it with: python -m scripts.measure_spreads
    pair_slippage: dict[str, float] = {}
    # Live trading only: try a post-only limit order first (maker fee 0.40%
    # instead of 0.80% taker), fall back to a market order after this many
    # seconds. 0 = always market orders.
    limit_order_wait_s: int = Field(600, ge=0)
    # Re-post an unfilled limit order at the new best price this often.
    limit_reprice_s: int = Field(120, gt=0)
    # Taker fee (market orders), used to size a buy so that its cost plus the
    # fee never exceeds what the account holds. 0.008 = 0.80% (Kraken Pro tier 1).
    taker_fee_rate: float = Field(0.008, ge=0, lt=0.05)


class RoutingConfig(BaseModel):
    """How orders move money between assets (bot/routing.py)."""

    # Asset held when the strategy is out of the market (the "rest" of the
    # portfolio). "EUR": every exit is a sale to EUR, taxable in France.
    # "USDC": the bot never touches EUR; exchanges between crypto-assets,
    # stablecoins included, are not taxable in France (only the withdrawal to
    # EUR is). Holding USDC = holding dollars: the EUR/USD rate moves its value.
    cash: str = "EUR"
    # Exchange a coin that shrinks directly for one that grows (ETH -> SOL)
    # instead of selling to cash and buying back. False = everything goes
    # through the cash asset, like before.
    swaps: bool = True
    # Intermediaries used when Kraken has no direct pair (XRP -> BTC -> TRX).
    # The cheapest route (fee + slippage of each order) is chosen. EUR is
    # only used as a last resort (a sale to EUR is taxable).
    hubs: list[str] = ["BTC", "USDC"]

    @field_validator("cash")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @field_validator("hubs")
    @classmethod
    def _upper_list(cls, v: list[str]) -> list[str]:
        return [h.upper() for h in v]


class ReportsConfig(BaseModel):
    """When the weekly Telegram report (report, paper vs backtest, chart) is sent."""

    timezone: str = "Europe/Paris"
    weekly_day: int = Field(0, ge=0, le=6)    # 0 = Monday
    weekly_hour: int = Field(9, ge=0, le=23)  # local time (summer / winter time handled)

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        from zoneinfo import ZoneInfo

        ZoneInfo(v)  # raises on an unknown time zone
        return v


class BacktestConfig(BaseModel):
    initial_capital: float = Field(1000, gt=0)


class Config(BaseModel):
    """Full configuration."""

    coins: list[str]
    quote: str = "EUR"
    timeframe: str = "30m"
    # Which strategy: "jump" (coin jumping / all-or-nothing trend following),
    # "ensemble" (multi-horizon trend with partial positions) or
    # "rotation" (hold the top-N momentum coins).
    strategy_type: Literal["jump", "ensemble", "rotation"] = "jump"
    # Language of the Telegram messages: "en" or "fr". Can be changed from
    # Telegram with /lang (saved in state/language.json, which then wins).
    language: Literal["en", "fr"] = "en"
    # Date from which the settings are frozen for the paper-trading
    # observation (bot/freeze.py). Informative: the bot detects any later
    # change itself and restarts the observation.
    frozen_since: date | None = None
    strategy: StrategyConfig = StrategyConfig()
    ensemble: EnsembleConfig = EnsembleConfig()
    rotation: RotationConfig = RotationConfig()
    risk: RiskConfig = RiskConfig()
    costs: CostConfig = CostConfig()
    routing: RoutingConfig = RoutingConfig()
    backtest: BacktestConfig = BacktestConfig()
    reports: ReportsConfig = ReportsConfig()

    @field_validator("coins")
    @classmethod
    def _check_coins(cls, v: list[str]) -> list[str]:
        if len(v) < 1:
            raise ValueError("at least one coin is required")
        if len(set(v)) != len(v):
            raise ValueError("a coin is listed twice")
        return [c.upper() for c in v]

    @property
    def bar_hours(self) -> float:
        """Length of one bar in hours (e.g. '30m' -> 0.5)."""
        return timeframe_to_hours(self.timeframe)


def timeframe_to_hours(tf: str) -> float:
    units = {"m": 1 / 60, "h": 1, "d": 24}
    try:
        return float(tf[:-1]) * units[tf[-1]]
    except (KeyError, ValueError):
        raise ValueError(f"unknown timeframe: {tf!r} (valid examples: 30m, 1h, 4h, 1d)")


def load_config(path: str | Path = "config.yaml") -> Config:
    """Read and validate the configuration file."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config(**raw)
