"""Dynamic queue limit (business case of the hand-over, page 1)."""

import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from operations_config import OperationsSettings
from services.operations_service import OperationsService
from services.queue_limit import compute_queue_limit, table_available_in

H, CLEAN = 15 * 60, 3 * 60


def table(table_id, capacity, state, release=None, cleaning=0.0):
    return {"id": table_id, "capacity": capacity, "state": state,
            "predicted_release_seconds": release, "cleaning_elapsed_seconds": cleaning}


def group(group_id, size, dwell):
    return {"group_id": group_id, "party_size": size, "dwell_seconds": dwell}


class ComputeQueueLimitTests(unittest.TestCase):
    def test_two_tables_of_four_ready_soon_give_eight_places(self):
        tables = [table("T-01", 4, "occupied", release=300), table("T-02", 4, "occupied", release=420),
                  table("T-03", 6, "occupied", release=2400)]
        result = compute_queue_limit(tables, [], H, CLEAN)
        self.assertEqual(result["limit_people"], 8)
        self.assertEqual([t["id"] for t in result["tables_soon"]], ["T-01", "T-02"])
        self.assertEqual(result["tables_soon"][0]["available_in_seconds"], 480.0)  # 5 min + 3 min cleaning
        self.assertEqual(result["room_left_people"], 8)

    def test_group_sizes_decide_who_is_seated(self):
        tables = [table("T-01", 4, "free"), table("T-02", 4, "ready")]
        groups = [group("g-new", 3, 20), group("g-old", 4, 300), group("g-mid", 2, 100)]
        result = compute_queue_limit(tables, groups, H, CLEAN)
        self.assertEqual(result["queue_people"], 9)
        self.assertEqual([p["group_id"] for p in result["placements"]], ["g-old", "g-mid"])  # oldest first
        self.assertEqual(result["seatable_people"], 6)
        self.assertEqual(result["over_limit_people"], 3)
        self.assertEqual(result["room_left_people"], 0)
        self.assertIn("3 personne(s)", result["message"])

    def test_smallest_table_that_fits_is_used(self):
        tables = [table("T-big", 6, "free"), table("T-small", 2, "free")]
        result = compute_queue_limit(tables, [group("a", 2, 50), group("b", 5, 10)], H, CLEAN)
        self.assertEqual({p["group_id"]: p["table_id"] for p in result["placements"]}, {"a": "T-small", "b": "T-big"})
        self.assertEqual(result["over_limit_people"], 0)

    def test_cleaning_time_counts(self):
        self.assertEqual(table_available_in(table("T", 4, "needs_cleaning", cleaning=60), CLEAN), 120)
        self.assertEqual(table_available_in(table("T", 4, "needs_cleaning", cleaning=999), CLEAN), 0)
        self.assertIsNone(table_available_in(table("T", 4, "occupied", release=None), CLEAN))
        late = compute_queue_limit([table("T", 4, "occupied", release=H)], [], H, CLEAN)
        self.assertEqual(late["limit_people"], 0)  # release + cleaning is beyond the horizon
        self.assertIn("Aucune table libre", late["message"])

    def test_group_larger_than_every_table_is_flagged(self):
        result = compute_queue_limit([table("T", 4, "free")], [group("big", 7, 30)], H, CLEAN)
        self.assertEqual(result["groups_too_big"], ["big"])
        self.assertEqual(result["over_limit_people"], 7)

    def test_no_tables(self):
        result = compute_queue_limit([], [group("a", 2, 5)], H, CLEAN)
        self.assertEqual(result["limit_people"], 0)
        self.assertIn("indisponible", result["message"])


class OperationsQueueLimitTests(unittest.TestCase):
    CALLS = ("close_open_table_visits", "close_table_visit", "expected_table_duration", "record_alert_event",
             "record_operational_snapshot", "record_queue_group", "start_table_visit", "update_table_visit_max")

    def setUp(self):
        self.stack = ExitStack()
        mocks = {name: self.stack.enter_context(patch(f"services.operations_service.{name}")) for name in self.CALLS}
        mocks["expected_table_duration"].return_value = 600.0  # 10 min per meal
        mocks["start_table_visit"].return_value = 1
        self.service = OperationsService([{"id": "T-01", "max": 4}, {"id": "T-02", "max": 4}])
        self.service.update_settings(OperationsSettings(queue_limit_horizon_minutes=15, expected_cleaning_minutes=3,
                                                        queue_alert_people=50))
        self.addCleanup(self.stack.close)

    def queue(self, groups, t):
        self.service.update_queue({
            "confirmed_queue_count": sum(g["party_size"] for g in groups),
            "confirmed_group_count": len(groups),
            "groups": groups + [group("walking-by", 1, 0.5)],  # not confirmed yet: ignored
        }, t)

    def test_limit_follows_the_room_and_alerts_when_exceeded(self):
        self.service.update_tables([{"id": "T-01", "guests": 4, "occupancy_seconds": 300},
                                    {"id": "T-02", "guests": 2, "occupancy_seconds": 200}], 300)
        limit = self.service.live_status()["queue_limit"]
        self.assertEqual(limit["limit_people"], 8)  # both release in <= 8 min, +3 min cleaning
        self.queue([group("g1", 4, 120), group("g2", 4, 60)], 301)
        self.assertNotIn("queue:limit", self.service.alerts)
        self.queue([group("g1", 4, 130), group("g2", 4, 70), group("g3", 3, 10)], 310)
        self.assertIn("queue:limit", self.service.alerts)
        self.assertIn("3 personne(s)", self.service.alerts["queue:limit"]["message"])
        self.queue([group("g1", 4, 140), group("g2", 4, 80)], 320)  # group 3 gave up
        self.assertNotIn("queue:limit", self.service.alerts)

    def test_cleaning_table_becomes_available_after_cleaning_time(self):
        self.service.update_tables([{"id": "T-01", "guests": 2, "occupancy_seconds": 100},
                                    {"id": "T-02", "guests": 0}], 100)
        self.service.update_tables([{"id": "T-01", "guests": 0}, {"id": "T-02", "guests": 0}], 160)
        limit = self.service.live_status()["queue_limit"]
        t01 = next(t for t in limit["tables_soon"] if t["id"] == "T-01")
        self.assertEqual(t01["available_in_seconds"], 180.0)
        self.service.table_action("T-01", "ready")
        t01 = next(t for t in self.service.live_status()["queue_limit"]["tables_soon"] if t["id"] == "T-01")
        self.assertEqual(t01["available_in_seconds"], 0.0)

    def test_groups_are_rebuilt_from_tracks_when_the_source_has_none(self):
        self.service.update_queue({
            "confirmed_queue_count": 2, "confirmed_group_count": 1,
            "tracks": [{"track_id": 1, "group_id": 1, "queue_state": "confirmed", "dwell_seconds": 5},
                       {"track_id": 2, "group_id": 1, "queue_state": "confirmed", "dwell_seconds": 5},
                       {"track_id": 3, "queue_state": "outside", "dwell_seconds": 0}]}, 10)
        limit = self.service.live_status()["queue_limit"]
        self.assertEqual(limit["queue_people"], 2)
        self.assertEqual(limit["placements"][0]["party_size"], 2)


if __name__ == "__main__":
    unittest.main()
