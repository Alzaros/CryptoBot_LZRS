"""
Small read-only web dashboard: portfolio curve vs holding BTC, positions,
order history, bot status.

    python -m bot.dashboard            # http://127.0.0.1:8080

It only listens on 127.0.0.1 (not reachable from the internet). To view it
from your computer, open an SSH tunnel:

    ssh -L 8080:localhost:8080 usr-alban@<your-vps>
    # then open http://localhost:8080 in your browser

Only uses the Python standard library and the bot's state files.
"""

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

STATE = Path("state")


def _svg_chart(h: pd.DataFrame, width: int = 900, height: int = 300) -> str:
    """Portfolio value vs holding BTC (same starting value), as inline SVG."""
    if len(h) < 2:
        return "<p>Not enough history yet (one point every 30 minutes).</p>"
    series = {"Bot": h["value"]}
    if h["btc"].notna().all():
        series["Hold BTC"] = h["btc"] / h["btc"].iloc[0] * h["value"].iloc[0]
    lo = min(s.min() for s in series.values())
    hi = max(s.max() for s in series.values())
    span = (hi - lo) or 1
    t0, t1 = h.index[0].value, h.index[-1].value
    pad = 40

    def pts(s):
        return " ".join(
            f"{pad + (t.value - t0) / (t1 - t0) * (width - 2 * pad):.1f},"
            f"{height - pad - (v - lo) / span * (height - 2 * pad):.1f}"
            for t, v in s.items()
        )

    colors = {"Bot": "#2563eb", "Hold BTC": "#f59e0b"}
    lines = "".join(f'<polyline fill="none" stroke="{colors[k]}" stroke-width="2" points="{pts(s)}"/>'
                    for k, s in series.items())
    legend = "".join(f'<tspan fill="{colors[k]}" dx="12">■ {k}</tspan>' for k in series)
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#fff;border:1px solid #ddd">'
            f'<text x="{pad}" y="20" font-size="13">{legend}</text>'
            f'<text x="4" y="{pad}" font-size="11">{hi:.0f}</text>'
            f'<text x="4" y="{height - pad}" font-size="11">{lo:.0f}</text>'
            f'<text x="{pad}" y="{height - 10}" font-size="11">{h.index[0]:%Y-%m-%d}</text>'
            f'<text x="{width - pad - 70}" y="{height - 10}" font-size="11">{h.index[-1]:%Y-%m-%d}</text>'
            f"{lines}</svg>")


def render(state: Path = STATE) -> str:
    esc = html.escape
    portfolio = json.loads((state / "paper_portfolio.json").read_text()) if (state / "paper_portfolio.json").exists() else None
    prices = json.loads((state / "last_prices.json").read_text()) if (state / "last_prices.json").exists() else {}
    control = json.loads((state / "control.json").read_text()) if (state / "control.json").exists() else {}
    hist_path = state / "equity.csv"
    h = pd.read_csv(hist_path, parse_dates=["time"]).set_index("time") if hist_path.exists() else pd.DataFrame()

    parts = ["<h1>KrakenBot <small>[PAPER]</small></h1>"]
    if control.get("paused"):
        parts.append(f"<p class='warn'>⏸️ Paused ({esc(str(control.get('reason', 'manual')))})</p>")
    if portfolio is None:
        parts.append("<p>No portfolio yet: start the bot first.</p>")
        return _page("".join(parts))

    px = prices.get("prices", {})
    value = portfolio["cash"] + sum(q * px.get(c, 0) for c, q in portfolio["qty"].items())
    perf = value / portfolio["start_value"] - 1
    parts.append(f"<p class='big'>{value:.2f} EUR <span class='{'pos' if perf >= 0 else 'neg'}'>{perf:+.1%}</span>"
                 f" since {esc(portfolio['started_at'][:10])} · peak {portfolio['peak']:.2f} EUR"
                 f" · prices at {esc(prices.get('time', '-')[:16])} UTC</p>")
    if not h.empty:
        parts.append(_svg_chart(h))

    rows = [f"<tr><td>EUR</td><td>{portfolio['cash']:.2f}</td><td>{portfolio['cash']:.2f}</td>"
            f"<td>{portfolio['cash'] / value:.0%}</td></tr>"]
    for c, q in portfolio["qty"].items():
        if q > 0:
            v = q * px.get(c, 0)
            rows.append(f"<tr><td>{esc(c)}</td><td>{q:.6g}</td><td>{v:.2f}</td><td>{v / value:.0%}</td></tr>")
    parts.append("<h2>Positions</h2><table><tr><th>Asset</th><th>Quantity</th><th>Value (EUR)</th><th>Weight</th></tr>"
                 + "".join(rows) + "</table>")

    fills = portfolio.get("fills", [])[-50:][::-1]
    frows = "".join(
        f"<tr><td>{esc(f['time'][:16])}</td><td class='{'pos' if f['side'] == 'buy' else 'neg'}'>{f['side']}</td>"
        f"<td>{esc(f['coin'])}</td><td>{f['qty']:.6g}</td><td>{f['price']:,.2f}</td><td>{f['value']:.2f}</td>"
        f"<td>{f['fee']:.2f}</td><td>{esc(f['reason'])}</td></tr>" for f in fills)
    parts.append("<h2>Last orders</h2><table><tr><th>Time (UTC)</th><th>Side</th><th>Coin</th><th>Qty</th>"
                 "<th>Price</th><th>Value</th><th>Fee</th><th>Reason</th></tr>" + (frows or "<tr><td colspan=8>None yet</td></tr>")
                 + "</table>")
    return _page("".join(parts))


def _page(body: str) -> str:
    return ("<!doctype html><html><head><meta charset='utf-8'><meta http-equiv='refresh' content='300'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'><title>KrakenBot</title><style>"
            "body{font-family:system-ui,sans-serif;max-width:960px;margin:2em auto;padding:0 1em;color:#111}"
            "table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #eee;padding:4px 6px;text-align:left}"
            ".big{font-size:1.3em}.pos{color:#15803d}.neg{color:#b91c1c}.warn{background:#fef3c7;padding:6px}"
            f"</style></head><body>{body}</body></html>")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        try:
            content = render().encode()
            self.send_response(200)
        except Exception as e:  # noqa: BLE001
            content = f"Error: {type(e).__name__}".encode()
            self.send_response(500)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args):  # keep the console quiet
        pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", default="127.0.0.1", help="keep 127.0.0.1 unless you know what you are doing")
    args = p.parse_args()
    print(f"Dashboard on http://{args.host}:{args.port}")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
