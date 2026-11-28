"""Tests du chargement des données (sans réseau)."""

import pandas as pd

from bot import data


def test_parse_binance_handles_ms_and_us_timestamps():
    ms = b"1704067200000,1,2,0.5,1.5,10,0,0,0,0,0,0\n"
    us = b"1735689600000000,1,2,0.5,1.5,10,0,0,0,0,0,0\n"
    a = data._parse_binance_csv(ms)
    b = data._parse_binance_csv(us)
    assert a["timestamp"].iloc[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert b["timestamp"].iloc[0] == pd.Timestamp("2025-01-01", tz="UTC")
    assert list(a.columns) == data.COLUMNS


def test_load_prices_aligns_on_common_period(tmp_path):
    idx = pd.date_range("2024-01-01", periods=10, freq="30min", tz="UTC")
    for coin, start in [("BTC", 0), ("ETH", 3)]:
        df = pd.DataFrame({"timestamp": idx[start:], "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
        data.save(df, data.csv_path(tmp_path, "binance", coin, "30m"))
    o, c = data.load_prices(["BTC", "ETH"], "30m", "binance", tmp_path)
    assert len(c) == 7 and c.index[0] == idx[3]
    assert list(c.columns) == ["BTC", "ETH"]
