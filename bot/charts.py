"""Portfolio chart (PNG) for Telegram.

Top: bot value vs holding BTC and vs holding the whole basket (equal parts).
Bottom: each coin of the basket, in % since the start of the chart.
"""

import io

import matplotlib

matplotlib.use("Agg")  # no screen on the VPS
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COIN_COLORS = {"BTC": "#f59e0b", "ETH": "#6366f1", "SOL": "#14b8a6", "XRP": "#64748b", "TRX": "#ef4444"}
OTHER_COLORS = ["#a855f7", "#22c55e", "#ec4899", "#0ea5e9", "#84cc16"]


def equity_chart_png(history: pd.DataFrame, title: str = "CryptoBot_LZRS [PAPER]",
                     prices: pd.DataFrame | None = None) -> bytes:
    """history: index = time, columns 'value' and 'btc' (BTC price, may be empty).
    prices: optional, index = time, one column per coin of the basket."""
    has_coins = prices is not None and len(prices.dropna(how="all")) > 1
    if has_coins:
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), dpi=110, sharex=True,
                                      gridspec_kw={"height_ratios": [3, 2]})
    else:
        fig, ax = plt.subplots(figsize=(8, 4), dpi=110)

    ax.plot(history.index, history["value"], label="Bot", color="#2563eb", linewidth=2)
    btc = history["btc"].dropna() if "btc" in history else pd.Series(dtype=float)
    if len(btc) > 1:
        start_value = history["value"].loc[btc.index[0]]
        ax.plot(btc.index, btc / btc.iloc[0] * start_value, label="Hold BTC", color="#f59e0b", linewidth=1.5)
    if has_coins:
        full = prices.dropna()  # times where every coin of the basket has a price
        if len(full) > 1 and full.index[0] in history.index:
            basket = (full / full.iloc[0]).mean(axis=1) * history["value"].loc[full.index[0]]
            ax.plot(basket.index, basket, label="Hold basket", color="#9ca3af", linewidth=1.5, linestyle="--")
    ax.set_title(title)
    ax.set_ylabel("EUR")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")

    if has_coins:
        others = iter(OTHER_COLORS)
        for coin in prices.columns:
            s = prices[coin].dropna()
            if len(s) < 2:
                continue
            color = COIN_COLORS.get(coin) or next(others, None)
            ax2.plot(s.index, (s / s.iloc[0] - 1) * 100, label=coin, color=color, linewidth=1.2)
        ax2.axhline(0, color="#9ca3af", linewidth=0.8)
        ax2.set_ylabel("% since start")
        ax2.grid(alpha=0.3)
        ax2.legend(loc="upper left", ncol=min(5, len(prices.columns)), fontsize=8)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()
