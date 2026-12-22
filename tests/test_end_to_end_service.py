"""End-to-end validation of a lunch service (hand-over, page 7).

A group waits, a table frees, the cleaning alert opens, staff marks the table
ready. We then check the queue, the estimated wait, the dynamic queue limit, the
service and long-wait alerts, the history, the CSV export and the alert log.
Runs on a real temporary SQLite database, without camera or GPU.
"""

import csv
import io
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import database.connection as connection
from database.repository import export_snapshot_rows, operations_history, sync_tables
from operations_config import OperationsSettings
from services.operations_service import OperationsService


def queue_stats(groups, completed=()):
    confirmed = [g for g in groups if g["dwell_seconds"] >= 3]
    return {
        "confirmed_queue_count": sum(g["party_size"] for g in confirmed),
        "confirmed_group_count": len(confirmed),
        "groups": groups,
        "completed_groups": list(completed),
        "average_wait_seconds": (sum(g["dwell_seconds"] for g in confirmed) / len(confirmed)) if confirmed else 0.0,
        "max_wait_seconds": max((g["dwell_seconds"] for g in confirmed), default=0.0),
        "staff_visible": 1,
    }


class LunchServiceEndToEndTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "restaurant.db"
        self.patch = patch.object(connection, "DATABASE_PATH", self.db)
        self.patch.start()
        connection.init_database()
        sync_tables([("T-01", 4), ("T-02", 2)])
        self.ops = OperationsService([{"id": "T-01", "max": 4}, {"id": "T-02", "max": 2}])
        self.ops.update_settings(OperationsSettings(
            service_alert_seconds=120, cleaning_alert_seconds=60, max_queue_wait_seconds=300,
            queue_alert_people=10, default_dining_minutes=10, history_sample_seconds=5,
            queue_limit_horizon_minutes=15, expected_cleaning_minutes=2))

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_full_lunch_service(self):
        ops = self.ops
        # 1. Both tables fill up; a group of 3 starts queuing at t=60.
        for t in range(0, 60, 5):
            ops.update_tables([{"id": "T-01", "guests": 4, "occupancy_seconds": t},
                               {"id": "T-02", "guests": 2, "occupancy_seconds": t}], t)
        group = {"group_id": "g1", "party_size": 3, "dwell_seconds": 0.0}
        for t in range(60, 400, 5):
            group["dwell_seconds"] = t - 60
            ops.update_tables([{"id": "T-01", "guests": 4, "occupancy_seconds": t},
                               {"id": "T-02", "guests": 2, "occupancy_seconds": t}], t)
            ops.update_queue(queue_stats([group]), t)
            if t == 200:
                ops.table_action("T-02", "served")  # waiter confirms T-02 only
        live = ops.live_status()

        # Queue and estimated wait: no table free, so the wait is the next release.
        self.assertEqual(live["queue_people"], 3)
        self.assertEqual(live["queue_groups"], 1)
        self.assertAlmostEqual(live["estimated_wait_seconds"], 600 - 395, delta=1)
        # Service alert for the table nobody confirmed, long-wait alert for the queue.
        self.assertIn("service:T-01", ops.alerts)
        self.assertNotIn("service:T-02", ops.alerts)
        self.assertIn("queue:wait", ops.alerts)
        # Dynamic limit: T-01 (4 seats) frees in ~205 s + 120 s cleaning -> group of 3 fits.
        limit = live["queue_limit"]
        self.assertEqual(limit["limit_people"], 6)
        self.assertEqual(limit["seatable_people"], 3)
        self.assertEqual(limit["placements"][0]["table_id"], "T-01")
        self.assertNotIn("queue:limit", ops.alerts)

        # 2. T-01 leaves at t=400 -> needs cleaning + alert, late after 60 s.
        ops.table_action("T-01", "served")
        ops.update_tables([{"id": "T-01", "guests": 0}, {"id": "T-02", "guests": 2, "occupancy_seconds": 400}], 400)
        self.assertEqual(ops.live_status()["tables"]["T-01"]["state"], "needs_cleaning")
        self.assertEqual(ops.alerts["cleaning:T-01"]["severity"], "warning")
        ops.update_tables([{"id": "T-01", "guests": 0}, {"id": "T-02", "guests": 2, "occupancy_seconds": 470}], 470)
        self.assertEqual(ops.alerts["cleaning:T-01"]["severity"], "danger")

        # 3. Staff marks T-01 ready: alert resolved, wait drops to 0, limit says "now".
        ops.table_action("T-01", "ready")
        live = ops.live_status()
        self.assertNotIn("cleaning:T-01", ops.alerts)
        self.assertEqual(live["tables"]["T-01"]["state"], "ready")
        self.assertEqual(live["estimated_wait_seconds"], 0.0)
        t01 = next(t for t in live["queue_limit"]["tables_soon"] if t["id"] == "T-01")
        self.assertEqual(t01["available_in_seconds"], 0.0)

        # 4. The group is seated: queue empties, the group is logged, alerts close.
        ops.update_queue(queue_stats([], completed=[{"group_id": "g1", "party_size": 3,
                                                      "wait_seconds": 415, "outcome": "entered"}]), 475)
        ops.update_tables([{"id": "T-01", "guests": 3, "occupancy_seconds": 0},
                           {"id": "T-02", "guests": 2, "occupancy_seconds": 480}], 480)
        self.assertNotIn("queue:wait", ops.alerts)
        self.assertEqual(ops.live_status()["queue_people"], 0)
        ops.end_run(480)

        # 5. History, CSV export and logs are filled.
        rows = export_snapshot_rows(1)
        self.assertEqual(len(rows), 83)  # one snapshot every 5 s of video (0-395 s, then 400, 470, 480)
        self.assertTrue(any(row["queue_people"] == 3 for row in rows))
        history = operations_history(1)
        self.assertTrue(history["hourly"])
        self.assertGreater(history["hourly"][-1]["average_queue"], 0)
        with closing(sqlite3.connect(self.db)) as conn:
            visits = conn.execute("SELECT COUNT(*) FROM table_visits WHERE ended_video_time IS NOT NULL").fetchone()[0]
            groups = conn.execute("SELECT party_size, wait_seconds, outcome FROM queue_group_visits").fetchall()
            events = {r[0] for r in conn.execute("SELECT alert_key || ':' || event FROM alerts_history")}
        self.assertGreaterEqual(visits, 2)
        self.assertEqual(groups, [(3, 415.0, "entered")])
        for expected in ("cleaning:T-01:opened", "cleaning:T-01:resolved", "queue:wait:opened",
                         "queue:wait:resolved", "service:T-01:opened"):
            self.assertIn(expected, events)

        # 6. CSV route of the API returns the same rows.
        from fastapi.testclient import TestClient
        from main import app

        response = TestClient(app).get("/api/operations/export.csv?hours=1")
        self.assertEqual(response.status_code, 200)
        parsed = list(csv.DictReader(io.StringIO(response.text)))
        self.assertEqual(len(parsed), len(rows))
        self.assertIn("queue_people", parsed[0])

    def test_queue_beyond_limit_raises_alert_then_clears(self):
        ops = self.ops
        ops.update_tables([{"id": "T-01", "guests": 4, "occupancy_seconds": 500},
                           {"id": "T-02", "guests": 0}], 500)  # T-02 free now, T-01 frees in 100 s
        groups = [{"group_id": "a", "party_size": 2, "dwell_seconds": 50},
                  {"group_id": "b", "party_size": 4, "dwell_seconds": 40},
                  {"group_id": "c", "party_size": 4, "dwell_seconds": 10}]
        ops.update_queue(queue_stats(groups), 501)
        limit = ops.live_status()["queue_limit"]
        self.assertEqual(limit["limit_people"], 6)
        self.assertEqual(limit["over_limit_people"], 4)
        self.assertIn("queue:limit", ops.alerts)
        ops.update_queue(queue_stats(groups[:2]), 520)  # group c gives up
        self.assertNotIn("queue:limit", ops.alerts)


if __name__ == "__main__":
    unittest.main()
