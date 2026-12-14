"""Backfill the history once, then fetch recent days daily. Both skip work that is already on disk.

    uv run python -m fpew.ingest.backfill history --start-year 2018
    uv run python -m fpew.ingest.backfill recent --days 14
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

from fpew.ingest.pihps import GridRequest, PihpsClient

RAW = Path("data/raw")


def year_requests(province_ids: list[int], start_year: int, today: date) -> list[GridRequest]:
    reqs = []
    for year in range(start_year, today.year + 1):
        end = min(date(year, 12, 31), today)
        for pid in province_ids:
            reqs.append(GridRequest(pid, date(year, 1, 1), end))
    return reqs


def already_fetched(raw_dir: Path, req: GridRequest, today: date) -> bool:
    """A finished past year never changes enough to fetch again; the current year always refetches."""
    return req.end.year < today.year and any(raw_dir.glob(f"*/{req.raw_name()}"))


def history(client: PihpsClient, start_year: int, today: date | None = None) -> list[Path]:
    today = today or date.today()
    pids = sorted(p["id"] for p in client.provinces())
    done = []
    for req in year_requests(pids, start_year, today):
        if already_fetched(client.raw_dir, req, today):
            continue
        done.append(client.grid(req))
        print(req.raw_name(), flush=True)
    return done


def recent(client: PihpsClient, days: int, today: date | None = None) -> list[Path]:
    """Refetch the last `days` calendar days for every province: new days, plus revisions to old ones."""
    today = today or date.today()
    start = today - timedelta(days=days)
    return [client.grid(GridRequest(p["id"], start, today)) for p in client.provinces()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["history", "recent"])
    ap.add_argument("--start-year", type=int, default=2018)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--pause", type=float, default=3.0)
    a = ap.parse_args()
    client = PihpsClient(RAW, pause_seconds=a.pause)
    paths = history(client, a.start_year) if a.mode == "history" else recent(client, a.days)
    print(f"{len(paths)} file ditulis ke {RAW}")


if __name__ == "__main__":
    main()
