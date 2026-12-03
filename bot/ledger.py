"""
Permanent record of every order of the bot, for the tax return.

The portfolio file only keeps the last 500 orders; this ledger keeps them
all, one CSV line per order (state/fills.csv in paper mode,
state/live/fills.csv in live mode). scripts/export_tax_csv.py turns it into
the export to keep for the tax return.

FRANCE ONLY: the tax columns follow French rules (taxpayers resident in
France); other countries tax crypto differently. Not tax advice.
French tax context: exchanges between crypto-assets,
stablecoins included, are not taxable; a sale for EUR is. For each taxable
sale, form 2086 uses the "prix total d'acquisition" method, which needs the
total value of the crypto portfolio at the time of the sale: it is recorded
here too (portfolio_value_eur). The Kraken account itself must be declared
every year (form 3916-bis).
"""

import csv
from pathlib import Path

COLUMNS = ["time_utc", "mode", "side", "pair", "base", "quote", "base_qty", "quote_qty", "price_in_quote",
           "base_price_eur", "value_eur", "fee_eur", "maker_share", "taxable_sale_to_eur",
           "portfolio_value_eur", "reason"]


def row(fill: dict, mode: str, portfolio_value: float | None) -> dict:
    """One ledger line from a Fill (as a dict)."""
    quote = fill.get("quote", "EUR")
    qty, price, value = float(fill["qty"]), float(fill["price"]), float(fill["value"])
    # Selling a crypto-asset for EUR (or buying EUR with one) is the taxable event.
    taxable = quote == "EUR" and fill["side"] == "sell" or fill["coin"] == "EUR" and fill["side"] == "buy"
    ms = fill.get("maker_share")
    return {
        "time_utc": fill["time"], "mode": mode, "side": fill["side"], "pair": f"{fill['coin']}/{quote}",
        "base": fill["coin"], "quote": quote, "base_qty": f"{qty:.10g}", "quote_qty": f"{qty * price:.10g}",
        "price_in_quote": f"{price:.10g}", "base_price_eur": f"{value / qty:.10g}" if qty else "",
        "value_eur": f"{value:.2f}", "fee_eur": f"{float(fill['fee']):.4f}",
        "maker_share": "" if ms is None else f"{ms:.3f}", "taxable_sale_to_eur": "yes" if taxable else "no",
        "portfolio_value_eur": "" if portfolio_value is None else f"{portfolio_value:.2f}",
        "reason": fill.get("reason", ""),
    }


class Ledger:
    def __init__(self, path: str | Path, mode: str):
        self.path = Path(path)
        self.mode = mode

    def append(self, fills: list[dict], portfolio_value: float | None) -> None:
        if not fills:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            for fill in fills:
                w.writerow(row(fill, self.mode, portfolio_value))

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, newline="") as f:
            return list(csv.DictReader(f))
