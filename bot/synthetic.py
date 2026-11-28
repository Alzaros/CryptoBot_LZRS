"""Made-up prices, for tests and for checking the install without network."""

import numpy as np
import pandas as pd


def synthetic_prices(
    coins: list[str], days: int = 365, bar_hours: float = 0.5, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A common "market" + a per-coin deviation that mean-reverts to 0.

    A (very rough) imitation of coins that move together but drift apart
    temporarily.
    """
    rng = np.random.default_rng(seed)
    n = int(days * 24 / bar_hours)
    market = np.cumsum(rng.normal(0, 0.004, n))
    own = np.zeros((n, len(coins)))
    for t in range(1, n):
        own[t] = 0.995 * own[t - 1] + rng.normal(0, 0.003, len(coins))
    logp = market[:, None] + own + np.log(np.linspace(100, 1, len(coins)))
    closes = np.exp(logp)
    opens = np.vstack([closes[0], closes[:-1]])  # open = previous close
    idx = pd.date_range("2024-01-01", periods=n, freq=pd.Timedelta(hours=bar_hours), tz="UTC")
    return pd.DataFrame(opens, idx, coins), pd.DataFrame(closes, idx, coins)
