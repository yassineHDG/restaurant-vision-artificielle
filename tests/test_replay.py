import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from services.replay import ReplayRecorder  # noqa: E402


def picture(value):
    return np.full((48, 64, 3), value, np.uint8)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def fill(self, recorder, items):
        for now, value, detector in items:
            recorder.add(picture(value), detector, now)
            while not recorder.pending.empty():
                time.sleep(0.002)
        recorder.close()

    def test_returns_the_frame_shown_at_that_moment(self):
        recorder = ReplayRecorder(Path(self.tmp.name), minutes=5, fps=5)
        self.fill(recorder, [(1000, 10, "yolo"), (1001, 100, "yolo"), (1002, 200, "frcnn")])
        jpeg, moment, detector = recorder.frame_at(1001.9)
        self.assertEqual((moment, detector), (1001, "yolo"))
        self.assertAlmostEqual(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).mean(), 100, delta=2)
        self.assertEqual(recorder.frame_at(5000)[1], 1002)
        self.assertEqual(recorder.frame_at(0)[1], 1000)
        self.assertEqual([c["detector"] for c in recorder.info()["detectors"]], ["yolo", "frcnn"])

    def test_old_minutes_are_deleted_from_disk(self):
        recorder = ReplayRecorder(Path(self.tmp.name), minutes=2, fps=5)
        self.fill(recorder, [(1000 + 20 * i, 50, "yolo") for i in range(20)])
        info = recorder.info()
        self.assertEqual((info["start"], info["end"]), (1260, 1380))
        self.assertLessEqual(len(list(Path(self.tmp.name).glob("*.mjpg"))), 4)
        self.assertIsNotNone(recorder.frame_at(1260))

    def test_frame_rate_is_limited_and_old_run_is_cleared(self):
        (Path(self.tmp.name) / "1.mjpg").write_bytes(b"old")
        recorder = ReplayRecorder(Path(self.tmp.name), minutes=1, fps=5)
        self.assertFalse((Path(self.tmp.name) / "1.mjpg").exists())
        self.fill(recorder, [(1000 + 0.05 * i, 50, "yolo") for i in range(21)])
        self.assertLessEqual(recorder.info()["frames"], 6)

    def test_disk_error_never_reaches_the_analysis(self):
        recorder = ReplayRecorder(Path(self.tmp.name), minutes=1, fps=5)
        with mock.patch.object(recorder, "_write", side_effect=OSError("disk full")):
            self.fill(recorder, [(1000, 50, "yolo")])
        self.assertIn("disk full", recorder.info()["error"])
        self.assertIsNone(recorder.frame_at(1000))

    def test_routes(self):
        from fastapi.testclient import TestClient

        import main

        recorder = ReplayRecorder(Path(self.tmp.name), minutes=1, fps=5)
        self.fill(recorder, [(1000, 50, "frcnn")])
        client = TestClient(main.app)  # no lifespan: the video processing is not started
        with mock.patch.object(main, "get_replay", return_value=recorder):
            self.assertTrue(client.get("/api/replay/dining").json()["available"])
            response = client.get("/api/replay/dining/frame?t=1000")
            self.assertEqual((response.status_code, response.headers["x-detector"]), (200, "frcnn"))
            self.assertEqual(client.get("/api/replay/kitchen").status_code, 404)
        with mock.patch.object(main, "get_replay", return_value=None):
            self.assertFalse(client.get("/api/replay/dining").json()["available"])
            self.assertEqual(client.get("/api/replay/dining/frame?t=1").status_code, 404)


if __name__ == "__main__":
    unittest.main()
