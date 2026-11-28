"""Portfolio chart (PNG) for Telegram: bot value vs holding BTC."""

import io

import matplotlib

matplotlib.use("Agg")  # no screen on the VPS
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def equity_chart_png(history: pd.DataFrame, title: str = "KrakenBot [PAPER]") -> bytes:
    """history: index = time, columns 'value' and 'btc' (BTC price, may be empty)."""
    fig, ax = plt.subplots(figsize=(8, 4), dpi=110)
    ax.plot(history.index, history["value"], label="Bot", color="#2563eb", linewidth=2)
    btc = history["btc"].dropna() if "btc" in history else pd.Series(dtype=float)
    if len(btc) > 1:
        start_value = history["value"].loc[btc.index[0]]
        ax.plot(btc.index, btc / btc.iloc[0] * start_value, label="Hold BTC", color="#f59e0b", linewidth=1.5)
    ax.set_title(title)
    ax.set_ylabel("EUR")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()
