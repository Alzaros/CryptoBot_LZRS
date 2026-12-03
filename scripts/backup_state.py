"""
Back up the state/ folder (simulated and real portfolio bookkeeping,
emergency blocks, equity and price history, order ledger, freeze record).

    python -m scripts.backup_state                       # backups/state-YYYYmmdd-HHMMSS.tar.gz
    python -m scripts.backup_state --keep 30 --telegram-weekday 0

--keep N            keep only the N latest archives (default 30)
--telegram-weekday  also send the archive to your Telegram chat on that day
                    (0 = Monday): a copy outside the VPS. state/ holds no
                    secret (keys stay in .env, never backed up here).

Restore: stop the bot, then
    tar -xzf backups/state-<date>.tar.gz     (recreates state/)
Run daily by deploy/cryptobot-backup.timer.
"""

import argparse
import tarfile
from pathlib import Path

import pandas as pd


def backup(state: Path, dest: Path, keep: int, now: pd.Timestamp | None = None) -> Path:
    now = now or pd.Timestamp.now(tz="UTC")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"state-{now:%Y%m%d-%H%M%S}.tar.gz"
    tmp = out.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        tar.add(state, arcname=state.name)
    tmp.replace(out)  # never leave a half-written archive with the right name
    for old in sorted(dest.glob("state-*.tar.gz"))[:-keep]:
        old.unlink()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state-dir", default="state")
    p.add_argument("--dest", default="backups")
    p.add_argument("--keep", type=int, default=30)
    p.add_argument("--telegram-weekday", type=int, choices=range(7))
    args = p.parse_args()

    out = backup(Path(args.state_dir), Path(args.dest), max(1, args.keep))
    print(f"Backup written: {out} ({out.stat().st_size / 1024:.0f} KB)")
    if args.telegram_weekday is not None and pd.Timestamp.now(tz="UTC").day_of_week == args.telegram_weekday:
        from bot.live import load_env
        from bot.notifier import Notifier

        load_env()
        ok = Notifier().send_document(out.read_bytes(), out.name, "CryptoBot_LZRS state backup")
        print("Sent to Telegram" if ok else "Could not send it to Telegram")


if __name__ == "__main__":
    main()
