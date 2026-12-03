"""State backups."""

import tarfile

import pandas as pd

from scripts.backup_state import backup


def test_backup_archives_state_and_keeps_the_latest(tmp_path):
    state = tmp_path / "state"
    (state / "live").mkdir(parents=True)
    (state / "paper_portfolio.json").write_text("{}")
    (state / "live" / "live_portfolio.json").write_text("{}")
    dest = tmp_path / "backups"
    for day in range(1, 6):
        out = backup(state, dest, keep=3, now=pd.Timestamp(f"2026-12-0{day}", tz="UTC"))
    archives = sorted(dest.glob("state-*.tar.gz"))
    assert len(archives) == 3 and archives[-1] == out
    with tarfile.open(out) as tar:
        assert {"state/paper_portfolio.json", "state/live/live_portfolio.json"} <= set(tar.getnames())
