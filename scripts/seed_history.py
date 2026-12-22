"""Fill the dashboard history with simulated past services (for the demo).

The history charts (hourly, daily, peak hours, CSV export) group snapshots by the
real time they were recorded, so a fresh install shows nothing until the site has
run for hours. This script runs the restaurant simulator for the last N days and
writes, every 5 minutes of opening time:
  * an operational snapshot (occupied tables, seated guests, queue, waiting time)
  * every queue group with its size, wait and outcome.

and every table visit (for the "rotation per table" panel), mapped onto the
dining tables of config/cameras.json.

Seeded rows are marked (snapshot video_time = -1, group key "sim:", visit
video times below -1e6) so they can be removed at any time with --remove.
They are simulated data: say so in the demo. Simulated visits also feed the
learned meal duration used for "next table free" (about 45 min here).

  python scripts/seed_history.py              # 14 simulated days ending yesterday
  python scripts/seed_history.py --days 30
  python scripts/seed_history.py --remove     # delete only the simulated rows
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import tempfile
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))  # the simulator is imported as the package "src.simulation"

SEED_MARK = -1.0
VISIT_MARK = -1e7  # simulated visits: video times are VISIT_MARK + seconds since opening
STEP = timedelta(minutes=5)


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def remove_seeded(conn) -> tuple[int, int]:
    snaps = conn.execute("DELETE FROM operational_snapshots WHERE video_time = ?", (SEED_MARK,)).rowcount
    groups = conn.execute("DELETE FROM queue_group_visits WHERE group_key LIKE 'sim:%'").rowcount
    conn.execute("DELETE FROM table_visits WHERE started_video_time < ?", (VISIT_MARK / 2,))
    return snaps, groups


def dining_tables(conn) -> list[tuple[int, str]]:
    """(db id, name) of the active dining tables, synchronised from config/cameras.json."""
    rows = conn.execute("SELECT id, name FROM tables WHERE active = 1 ORDER BY name").fetchall()
    if rows:
        return rows
    from cameras import load_camera_config
    from database.repository import sync_tables

    dining = next(c for c in load_camera_config()["cameras"] if c["role"] == "dining")
    sync_tables([(t["id"], t["capacity"]) for t in dining.get("regions", {}).get("tables", [])])
    return conn.execute("SELECT id, name FROM tables WHERE active = 1 ORDER BY name").fetchall()


def _party_window(party: dict) -> tuple[datetime, datetime]:
    arrived = _ts(party["arrived_at"])
    if party.get("queue_exit_at"):
        return arrived, _ts(party["queue_exit_at"])
    return arrived, arrived + timedelta(seconds=float(party.get("observed_queue_seconds") or 0))


def _visit_window(visit: dict) -> tuple[datetime, datetime]:
    end = visit.get("departed_at") or visit.get("observed_until")
    seated = _ts(visit["seated_at"])
    return seated, _ts(end) if end else seated


def snapshots_for_day(parties: list[dict], visits: list[dict], tables: int, opens: datetime,
                      closes: datetime, rng: random.Random) -> list[tuple]:
    party_windows = [(*_party_window(p), int(p["party_size"])) for p in parties]
    visit_windows = [(*_visit_window(v), int(v["party_size"]), v["table_id"]) for v in visits]
    rows = []
    t = opens
    while t <= closes:
        seated = [v for v in visit_windows if v[0] <= t < v[1]]
        queue = [p for p in party_windows if p[0] <= t < p[1]]
        waits = [(t - p[0]).total_seconds() for p in queue]
        rows.append((
            t.isoformat(timespec="seconds"), SEED_MARK, len({v[3] for v in seated}), tables,
            sum(v[2] for v in seated), sum(p[2] for p in queue), len(queue),
            1 + int(len(seated) >= tables // 2) + rng.randint(0, 1),
            round(sum(waits) / len(waits), 2) if waits else 0.0,
        ))
        t += STEP
    return rows


def main(argv=None) -> int:
    from database.connection import get_connection, init_database
    from src.simulation.config import SimulationConfig
    from src.simulation.dataset import write_dataset

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--config", default=str(ROOT / "config" / "simulation.json"))
    parser.add_argument("--remove", action="store_true", help="delete the simulated rows and stop")
    args = parser.parse_args(argv)

    init_database()
    with closing(get_connection()) as conn, conn:
        snaps, groups = remove_seeded(conn)
    if snaps or groups:
        print(f"Anciennes données simulées supprimées: {snaps} relevés, {groups} groupes")
    if args.remove:
        return 0

    config = SimulationConfig.load(args.config)
    start = date.today() - timedelta(days=args.days)
    rng = random.Random(args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "sim"
        write_dataset(config, start, args.days, args.seed, out)
        with (out / "parties.csv").open(encoding="utf-8") as handle:
            parties = list(csv.DictReader(handle))
        with (out / "visits.csv").open(encoding="utf-8") as handle:
            visits = list(csv.DictReader(handle))

    tables = len(config.tables)
    snapshot_rows, group_rows = [], []
    for day in sorted({p["date"] for p in parties}):
        day_parties = [p for p in parties if p["date"] == day]
        day_visits = [v for v in visits if v["date"] == day]
        times = [_party_window(p)[1] for p in day_parties] + [_party_window(p)[0] for p in day_parties] + \
                [_visit_window(v)[1] for v in day_visits]
        opens = min(times).replace(minute=0, second=0, microsecond=0)
        snapshot_rows += snapshots_for_day(day_parties, day_visits, tables, opens, max(times), rng)
        for party in day_parties:
            wait = float(party["observed_queue_seconds"] or 0)
            if wait <= 0:
                continue
            group_rows.append((f"sim:{party['party_id']}", int(party["party_size"]), wait,
                               "entered" if party["outcome"] == "seated" else "left_queue",
                               _party_window(party)[1].isoformat(timespec="seconds")))

    with closing(get_connection()) as conn:
        db_tables = dining_tables(conn)
    sim_tables = sorted({v["table_id"] for v in visits})
    table_map = {name: db_tables[i % len(db_tables)][0] for i, name in enumerate(sim_tables)} if db_tables else {}
    visit_rows = []
    for visit in visits:
        seated, ended = _visit_window(visit)
        if visit["table_id"] not in table_map or ended <= seated:
            continue
        day_start = seated.replace(hour=0, minute=0, second=0, microsecond=0)
        visit_rows.append((table_map[visit["table_id"]], seated.isoformat(timespec="seconds"),
                           ended.isoformat(timespec="seconds"),
                           VISIT_MARK + (seated - day_start).total_seconds(),
                           VISIT_MARK + (ended - day_start).total_seconds(), int(visit["party_size"])))

    with closing(get_connection()) as conn, conn:
        conn.executemany(
            """INSERT INTO table_visits (table_id, started_at_utc, ended_at_utc, started_video_time,
                                         ended_video_time, max_people) VALUES (?, ?, ?, ?, ?, ?)""",
            visit_rows)
        conn.executemany(
            """INSERT INTO operational_snapshots
               (recorded_at, video_time, occupied_tables, total_tables, seated_guests,
                queue_people, queue_groups, staff_visible, average_wait_seconds)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", snapshot_rows)
        conn.executemany(
            """INSERT INTO queue_group_visits (group_key, party_size, wait_seconds, outcome, recorded_at)
               VALUES (?, ?, ?, ?, ?)""", group_rows)
    print(f"{args.days} jours simulés ({start} -> {date.today() - timedelta(days=1)}): "
          f"{len(snapshot_rows)} relevés, {len(group_rows)} groupes en file, {len(visit_rows)} passages aux tables.")
    print("Ouvrez le site, section Historique (7 j / 30 j). Pour retirer ces données: --remove")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
