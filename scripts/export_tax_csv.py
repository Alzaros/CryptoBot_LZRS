"""
Export every order of the bot to a CSV for the FRENCH tax return.

FRANCE ONLY: the "taxable_sale_to_eur" column and the portfolio value follow
French rules for individuals resident in France (form 2086, form 3916-bis).
Other countries tax crypto differently: do not rely on these columns there.

    python -m scripts.export_tax_csv                      # mode of .env (MODE=paper or live)
    python -m scripts.export_tax_csv --mode live --year 2027 --out kraken-2027.csv

Columns: date (UTC), pair, side, quantities, price in the quote currency and
in EUR, EUR value, fee in EUR, whether it is a taxable sale to EUR, the total
portfolio value at that moment (needed by form 2086), and the reason.

Source: state/<mode>/fills.csv (every order since this feature exists),
completed with the orders still in the portfolio file (its last 500 orders)
for older ones. Kraken's own history (Kraken > History > Export) remains the
reference: keep it next to this file.

Not tax advice. French rules: a sale for EUR is taxable (form 2086, "prix total
d'acquisition" method); crypto/crypto exchanges, USDC included, are not; the
foreign Kraken account is declared every year (form 3916-bis).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from bot.ledger import COLUMNS, Ledger, row


def collect(state: Path, mode: str) -> list[dict]:
    rows = Ledger(state / "fills.csv", mode).read()
    seen = {(r["time_utc"], r["pair"], r["side"]) for r in rows}
    portfolio = state / ("live_portfolio.json" if mode == "live" else "paper_portfolio.json")
    if portfolio.exists():
        for f in json.loads(portfolio.read_text()).get("fills", []):
            r = row(f, mode, None)  # older orders: total portfolio value not recorded
            if (r["time_utc"], r["pair"], r["side"]) not in seen:
                rows.append(r)
    return sorted(rows, key=lambda r: r["time_utc"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["paper", "live"], help="default: MODE in .env")
    p.add_argument("--year", type=int, help="only this calendar year (UTC)")
    p.add_argument("--out", help="output file (default: stdout)")
    args = p.parse_args()

    from bot.live import get_mode, load_env, state_dir_for

    load_env()
    mode = args.mode or get_mode()
    rows = collect(state_dir_for(mode), mode)
    if args.year:
        rows = [r for r in rows if r["time_utc"].startswith(str(args.year))]
    out = open(args.out, "w", newline="") if args.out else sys.stdout
    w = csv.DictWriter(out, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(rows)
    if args.out:
        out.close()
        taxable = sum(r["taxable_sale_to_eur"] == "yes" for r in rows)
        fees = sum(float(r["fee_eur"]) for r in rows)
        print(f"{len(rows)} orders written to {args.out} ({taxable} taxable sales to EUR, {fees:.2f} EUR of fees)",
              file=sys.stderr)


if __name__ == "__main__":
    main()
