"""Regression test for the dashboard demo scenario and table readiness."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dashboard_demo import app, change_step, snapshot, table_action


class DashboardDemoTests(unittest.IsolatedAsyncioTestCase):
    async def test_five_steps_and_mark_table_ready(self):
        async with app.router.lifespan_context(app):
            initial = snapshot()
            self.assertEqual(initial["step"]["number"], 1)
            self.assertEqual(initial["step"]["total"], 5)
            self.assertEqual(initial["status"]["occupied_tables"], 2)
            self.assertEqual(initial["status"]["seated_guests"], 6)

            arrival = change_step("next")
            self.assertEqual(arrival["step"]["number"], 2)
            self.assertEqual(arrival["queue"]["confirmed_queue_count"], 2)
            self.assertEqual(arrival["queue"]["confirmed_group_count"], 1)
            self.assertEqual(arrival["operations"]["estimated_wait_seconds"], 300)

            passer = change_step("next")
            self.assertEqual(passer["step"]["number"], 3)
            self.assertEqual(passer["queue"]["confirmed_queue_count"], 2)
            self.assertEqual(passer["queue"]["confirmed_group_count"], 1)
            self.assertTrue(any(track["queue_state"] == "outside" for track in passer["queue"]["tracks"]))

            departure = change_step("next")
            self.assertEqual(departure["step"]["number"], 4)
            self.assertEqual(departure["status"]["available_tables"], 0)
            self.assertEqual(departure["operations"]["tables"]["T-01"]["state"], "needs_cleaning")
            self.assertEqual([alert["id"] for alert in departure["operations"]["alerts"]], ["cleaning:T-01"])
            self.assertEqual(departure["operations"]["estimated_wait_seconds"], 880)

            disconnect = change_step("next")
            self.assertEqual(disconnect["step"]["number"], 5)
            self.assertEqual(disconnect["operations"]["cameras"]["entrance"]["state"], "stale")
            self.assertEqual(disconnect["operations"]["cameras"]["dining"]["state"], "running")
            self.assertEqual(disconnect["queue"]["confirmed_queue_count"], 2)

            table_action("T-01", "ready")
            ready = snapshot()
            self.assertEqual(ready["operations"]["tables"]["T-01"]["state"], "ready")
            self.assertEqual(ready["status"]["available_tables"], 1)
            self.assertEqual(ready["operations"]["estimated_wait_seconds"], 0)
            self.assertEqual(ready["operations"]["alerts"], [])
