"""
Données de prix : téléchargement et chargement.

Format sur disque : un fichier CSV par crypto dans data/<source>/, nommé
<COIN>_<timeframe>.csv, avec les colonnes :
    timestamp (UTC), open, high, low, close, volume

Deux sources :
  - "binance" : archives publiques data.binance.vision (paires en USDT).
    Plusieurs années d'historique en 30 min, gratuit, sans compte.
    Idéal pour le backtest : la stratégie compare les cryptos ENTRE ELLES,
    et ces rapports de prix sont quasiment identiques d'une plateforme à
    l'autre. Seule l'unité du capital change (USDT au lieu d'EUR).
  - "kraken" : API publique de Kraken via ccxt (sans clé). Kraken ne donne
    que les 720 dernières bougies (15 jours en 30 min) : suffisant pour
    démarrer le bot en direct, pas pour un backtest.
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
# Source Binance (archives mensuelles publiques)
# ----------------------------------------------------------------------
BINANCE_URL = "https://data.binance.vision/data/spot/monthly/klines/{sym}/{tf}/{sym}-{tf}-{y:04d}-{m:02d}.zip"


def _parse_binance_csv(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), header=None)
    if not str(df.iloc[0, 0]).isdigit():  # certains fichiers ont une ligne d'en-tête
        df = df.iloc[1:]
    df = df.iloc[:, :6].astype(float)
    df.columns = COLUMNS
    ts = df["timestamp"]
    # Depuis 2025, Binance donne les dates en microsecondes au lieu de millisecondes.
    ts = ts.where(ts < 1e14, ts / 1000)
    df["timestamp"] = pd.to_datetime(ts.astype("int64"), unit="ms", utc=True)
    return df


def download_binance(coin: str, timeframe: str, start: date, end: date | None = None) -> pd.DataFrame:
    """Télécharge l'historique <coin>/USDT mois par mois."""
    end = end or date.today()
    sym = f"{coin}USDT"
    frames = []
    y, m = start.year, start.month
    while (y, m) < (end.year, end.month):  # le mois en cours n'est pas encore archivé
        url = BINANCE_URL.format(sym=sym, tf=timeframe, y=y, m=m)
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
                    frames.append(_parse_binance_csv(z.read(z.namelist()[0])))
            print(f"  {sym} {y}-{m:02d} ok")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            print(f"  {sym} {y}-{m:02d} absent (crypto pas encore listée ?)")
        m += 1
        if m > 12:
            y, m = y + 1, 1
    if not frames:
        raise RuntimeError(f"aucune donnée trouvée pour {sym}")
    return _clean(pd.concat(frames))


# ----------------------------------------------------------------------
# Source Kraken (API publique, sans clé)
# ----------------------------------------------------------------------
def download_kraken(coin: str, quote: str, timeframe: str, limit: int = 720) -> pd.DataFrame:
    """Les dernières bougies Kraken (720 maximum, limite de Kraken)."""
    import ccxt  # importé ici pour ne pas l'exiger lors d'un simple backtest

    ex = ccxt.kraken({"enableRateLimit": True})
    rows = ex.fetch_ohlcv(f"{coin}/{quote}", timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    time.sleep(1)
    return _clean(df)


# ----------------------------------------------------------------------
# Chargement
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
    """Charge les CSV et renvoie (opens, closes) alignés sur les mêmes dates.

    On ne garde que la période où TOUTES les cryptos ont des données
    (la plus récente du panier fixe donc le début du backtest).
    Les petits trous (bougie manquante) sont comblés avec le dernier prix connu.
    """
    opens, closes = {}, {}
    for coin in coins:
        path = csv_path(data_dir, source, coin, timeframe)
        if not path.exists():
            raise FileNotFoundError(f"{path} introuvable : lance d'abord scripts/download_data.py")
        df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
        opens[coin], closes[coin] = df["open"], df["close"]

    o = pd.DataFrame(opens)[coins]
    c = pd.DataFrame(closes)[coins]
    start = c.apply(pd.Series.first_valid_index).max()
    end = c.apply(pd.Series.last_valid_index).min()
    o, c = o.loc[start:end].ffill(limit=4), c.loc[start:end].ffill(limit=4)
    ok = o.notna().all(axis=1) & c.notna().all(axis=1)
    return o[ok], c[ok]
