"""
Live Kraken prices (public API, no key needed).
"""

import time

import pandas as pd

from bot.config import Config


class KrakenMarket:
    def __init__(self, cfg: Config):
        import ccxt

        self.cfg = cfg
        self.ex = ccxt.kraken({"enableRateLimit": True})
        self._markets = None

    def symbol(self, coin: str) -> str:
        return f"{coin}/{self.cfg.quote}"

    def closed_bars(self, coin: str, timeframe: str, limit: int = 720) -> pd.DataFrame:
        """CLOSED bars only (the bar still in progress is dropped), indexed by open time."""
        rows = self._retry(lambda: self.ex.fetch_ohlcv(self.symbol(coin), timeframe=timeframe, limit=limit))
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp").sort_index()
        bar = pd.Timedelta(timeframe.replace("m", "min"))
        return df[df.index + bar <= pd.Timestamp.now(tz="UTC")]

    def min_amount(self, coin: str) -> float:
        """Minimum order quantity on Kraken for this coin."""
        if self._markets is None:
            self._markets = self._retry(self.ex.load_markets)
        m = self._markets.get(self.symbol(coin), {})
        return float(((m.get("limits") or {}).get("amount") or {}).get("min") or 0)

    def pairs(self) -> set[tuple[str, str]]:
        """Every active spot pair on Kraken, as (base, quote): ("ETH", "BTC")..."""
        if self._markets is None:
            self._markets = self._retry(self.ex.load_markets)
        return {(m["base"], m["quote"]) for m in self._markets.values()
                if m.get("spot", True) and m.get("active", True) is not False}

    def price(self, asset: str) -> float:
        """Last EUR price of an asset outside the basket (e.g. USDC)."""
        t = self._retry(lambda: self.ex.fetch_ticker(f"{asset}/{self.cfg.quote}"))
        return float(t["last"])

    def usd_price(self, asset: str) -> float:
        """Last USD price of an asset (e.g. USDC/USD, to watch its peg)."""
        t = self._retry(lambda: self.ex.fetch_ticker(f"{asset}/USD"))
        return float(t["last"])

    @staticmethod
    def _retry(fn, attempts: int = 3):
        for i in range(attempts):
            try:
                return fn()
            except Exception:  # noqa: BLE001
                if i == attempts - 1:
                    raise
                time.sleep(5 * (i + 1))
