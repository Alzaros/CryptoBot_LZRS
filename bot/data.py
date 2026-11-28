"""
Price data: download and loading.

On-disk format: one CSV per coin in data/<source>/, named
<COIN>_<timeframe>.csv, with columns:
    timestamp (UTC), open, high, low, close, volume

Two sources:
  - "binance": public archives at data.binance.vision (USDT pairs).
    Several years of 30-minute history, free, no account needed.
    Good for backtesting: the strategies compare coins WITH EACH OTHER and
    against their own trend, and those price ratios are nearly identical
    across exchanges. Only the capital's unit changes (USDT instead of EUR).
  - "kraken": Kraken public API via ccxt (no key). Kraken only serves the
    last 720 bars (15 days at 30 min): enough to run the live bot, not
    enough for a backtest.
"""

import io
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def csv_path(data_dir: str | Path, source: str, coin: str, timeframe: str) -> Path:
    return Path(data_dir) / source / f"{coin}_{timeframe}.csv"


# ----------------------------------------------------------------------
# Binance source (public monthly archives)
# ----------------------------------------------------------------------
BINANCE_URL = "https://data.binance.vision/data/spot/monthly/klines/{sym}/{tf}/{sym}-{tf}-{y:04d}-{m:02d}.zip"


def _parse_binance_csv(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), header=None)
    if not str(df.iloc[0, 0]).isdigit():  # some files have a header row
        df = df.iloc[1:]
    df = df.iloc[:, :6].astype(float)
    df.columns = COLUMNS
    ts = df["timestamp"]
    # Since 2025 Binance uses microseconds instead of milliseconds.
    ts = ts.where(ts < 1e14, ts / 1000)
    df["timestamp"] = pd.to_datetime(ts.astype("int64"), unit="ms", utc=True)
    return df


def download_binance(coin: str, timeframe: str, start: date, end: date | None = None) -> pd.DataFrame:
    """Download <coin>/USDT history month by month."""
    end = end or date.today()
    sym = f"{coin}USDT"
    frames = []
    y, m = start.year, start.month
    while (y, m) < (end.year, end.month):  # the current month is not archived yet
        url = BINANCE_URL.format(sym=sym, tf=timeframe, y=y, m=m)
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
                    frames.append(_parse_binance_csv(z.read(z.namelist()[0])))
            print(f"  {sym} {y}-{m:02d} ok")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            print(f"  {sym} {y}-{m:02d} missing (coin not listed yet?)")
        m += 1
        if m > 12:
            y, m = y + 1, 1
    if not frames:
        raise RuntimeError(f"no data found for {sym}")
    return _clean(pd.concat(frames))


# ----------------------------------------------------------------------
# Kraken source (public API, no key)
# ----------------------------------------------------------------------
def download_kraken(coin: str, quote: str, timeframe: str, limit: int = 720) -> pd.DataFrame:
    """Latest Kraken bars (720 at most, a Kraken limit)."""
    import ccxt  # imported here so a plain backtest doesn't need it

    ex = ccxt.kraken({"enableRateLimit": True})
    rows = ex.fetch_ohlcv(f"{coin}/{quote}", timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    time.sleep(1)
    return _clean(df)


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    return df.reset_index(drop=True)


def save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_prices(
    coins: list[str], timeframe: str, source: str, data_dir: str | Path = "data"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the CSVs and return (opens, closes) aligned on the same timestamps.

    Only the period where ALL coins have data is kept (so the most recent
    coin of the basket sets the backtest start). Small gaps (a missing bar)
    are filled with the last known price.
    """
    opens, closes = {}, {}
    for coin in coins:
        path = csv_path(data_dir, source, coin, timeframe)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run scripts/download_data.py first")
        df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
        opens[coin], closes[coin] = df["open"], df["close"]

    o = pd.DataFrame(opens)[coins]
    c = pd.DataFrame(closes)[coins]
    start = c.apply(pd.Series.first_valid_index).max()
    end = c.apply(pd.Series.last_valid_index).min()
    o, c = o.loc[start:end].ffill(limit=4), c.loc[start:end].ffill(limit=4)
    ok = o.notna().all(axis=1) & c.notna().all(axis=1)
    return o[ok], c[ok]
