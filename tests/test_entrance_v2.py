"""Entrance v2: hysteresis, re-linking, camera gaps, entry line, co-movement groups."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluation.entrance_eval import evaluate_scenario  # noqa: E402
from services.entrance_processor import EntranceProcessor  # noqa: E402
from services.person_roles import PersonRoleTracker  # noqa: E402
from services.trajectory import FEATURE_NAMES, window_features, window_sequence  # noqa: E402
from simulation.entrance_scenarios import named_scenarios, render  # noqa: E402

W, H = 1000, 1000
REGIONS = {
    "queue_polygon": [[0.1, 0.4], [0.5, 0.4], [0.5, 0.8], [0.1, 0.8]],
    "transit_polygon": [[0.0, 0.85], [1.0, 0.85], [1.0, 1.0], [0.0, 1.0]],
    "interior_polygon": [[0.1, 0.0], [0.5, 0.0], [0.5, 0.3], [0.1, 0.3]],
    "entry_line": [[0.1, 0.35], [0.5, 0.35]],
}


def person(track_id, x, y, role="unknown", height=200.0):
    return {
        "track_id": track_id,
        "xyxy": [x - 40, y - height, x + 40, y],
        "center": [x, y],
        "score": 0.9,
        "role": role,
    }


def make_processor():
    return EntranceProcessor({"regions": REGIONS}, frame_rate=10, classifier=False)


def run(processor, frames):
    stats = None
    completed = []
    for t, people in frames:
        stats = processor.analyze(people, t, W, H)
        completed.extend(stats["completed_groups"])
    return stats, completed


class EntranceV2Tests(unittest.TestCase):
    def test_role_model_path_does_not_crash_on_staff_detection(self):
        tracker = PersonRoleTracker(frame_rate=10)
        tensor = lambda values: SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.asarray(values))))  # noqa: E731
        boxes = SimpleNamespace(
            xyxy=tensor([[0, 0, 10, 20]]), cls=tensor([2]), conf=tensor([0.9]),
            __len__=lambda self=None: 1,
        )
        role_result = SimpleNamespace(boxes=type("B", (), {
            "xyxy": boxes.xyxy, "cls": boxes.cls, "conf": boxes.conf, "__len__": lambda self: 1,
        })(), names={2: "staff"})
        visible, score = tracker._model_staff_visible(role_result, [0, 0, 10, 20])
        self.assertTrue(visible)
        self.assertAlmostEqual(score, 0.9)

    def test_passerby_crossing_the_queue_creates_no_group(self):
        processor = make_processor()
        frames = [(i / 10, [person(1, 50 + i * 30, 600)]) for i in range(40)]
        frames += [(4.0 + i / 10, []) for i in range(1, 40)]
        stats, completed = run(processor, frames)
        self.assertEqual(completed, [])
        self.assertEqual(stats["confirmed_queue_count"], 0)

    def test_short_exit_from_the_polygon_keeps_the_timer(self):
        processor = make_processor()
        frames = []
        for i in range(60):
            t = i / 10
            x = 300 if not (20 <= i < 25) else 300
            y = 600 if not (20 <= i < 25) else 830  # 0.5 s just outside the queue
            frames.append((t, [person(1, x, y)]))
        stats, _ = run(processor, frames)
        self.assertEqual(stats["tracks"][0]["queue_state"], "confirmed")
        self.assertGreaterEqual(stats["tracks"][0]["dwell_seconds"], 5.8)

    def test_id_switch_is_relinked_and_keeps_the_wait(self):
        processor = make_processor()
        frames = [(i / 10, [person(1, 300, 600)]) for i in range(40)]
        frames += [(4.0 + i / 10, []) for i in range(1, 5)]
        frames += [(4.5 + i / 10, [person(7, 305, 602)]) for i in range(10)]
        stats, _ = run(processor, frames)
        track = stats["tracks"][0]
        self.assertEqual(track["track_id"], 7)
        self.assertEqual(track["relinked_from"], [1])
        self.assertEqual(track["queue_state"], "confirmed")
        self.assertGreater(track["dwell_seconds"], 5.0)

    def test_camera_gap_keeps_the_group_open(self):
        processor = make_processor()
        frames = [(i / 10, [person(1, 300, 600)]) for i in range(50)]
        # 8 s cut, the tracker restarts with a new id
        frames += [(13.0 + i / 10, [person(2, 302, 601)]) for i in range(30)]
        stats, completed = run(processor, frames)
        self.assertEqual(completed, [])
        self.assertEqual(stats["camera_gaps"], 1)
        self.assertEqual(stats["confirmed_group_count"], 1)
        self.assertGreater(stats["groups"][0]["dwell_seconds"], 15.0)

    def test_entry_line_counts_entries_and_ignores_staff(self):
        processor = make_processor()
        frames = []
        for i in range(30):
            y = 600 - i * 15  # walks up from the queue into the interior
            frames.append((i / 10, [person(1, 300, y), person(2, 400, y, role="staff")]))
        stats, _ = run(processor, frames)
        self.assertEqual(stats["entries"], 1)
        self.assertEqual(stats["exits"], 0)
        self.assertEqual(stats["staff_crossings"], 1)

    def test_people_walking_in_together_form_one_group(self):
        processor = make_processor()
        frames = []
        for i in range(80):
            t = i / 10
            y = max(600, 950 - i * 25)
            frames.append((t, [person(1, 250, y), person(2, 330, y)]))
        # a second party arrives later and stands nearby
        for i in range(80, 160):
            t = i / 10
            y3 = max(620, 950 - (i - 80) * 25)
            frames.append((t, [person(1, 250, 600), person(2, 330, 600), person(3, 410, y3)]))
        stats, _ = run(processor, frames)
        groups = {track["track_id"]: track["group_id"] for track in stats["tracks"]}
        self.assertEqual(groups[1], groups[2])
        self.assertNotEqual(groups[3], groups[1])
        sizes = sorted(group["party_size"] for group in stats["groups"])
        self.assertEqual(sizes, [1, 2])

    def test_slow_walker_in_the_queue_zone_is_not_confirmed(self):
        processor = make_processor()
        frames = [(i / 10, [person(1, 120 + i * 9, 600)]) for i in range(45)]  # 0.45 h/s
        stats, _ = run(processor, frames)
        self.assertNotEqual(stats["tracks"][0]["queue_state"], "confirmed")

    def test_finish_closes_open_groups(self):
        processor = make_processor()
        run(processor, [(i / 10, [person(1, 300, 600)]) for i in range(50)])
        completed = processor.finish(4.9)
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["outcome"], "in_queue_at_end")


class TrajectoryFeatureTests(unittest.TestCase):
    def test_features_separate_standing_from_walking(self):
        rng = np.random.default_rng(0)
        standing = [(i / 10, 500 + rng.normal(0, 2), 500 + rng.normal(0, 2), 200) for i in range(30)]
        walking = [(i / 10, 100 + i * 15, 500, 200) for i in range(30)]
        f_stand = dict(zip(FEATURE_NAMES, window_features(standing)))
        f_walk = dict(zip(FEATURE_NAMES, window_features(walking)))
        self.assertGreater(f_stand["stationary_ratio"], 0.8)
        self.assertLess(f_walk["stationary_ratio"], 0.1)
        self.assertGreater(f_walk["straightness"], 0.95)
        self.assertEqual(window_sequence(walking).shape, (30, 5))
        self.assertIsNone(window_features(walking[:3]))


class NamedScenarioRegressionTests(unittest.TestCase):
    """Business expectations from the GPU hand-over (page 6) on synthetic clips."""

    @classmethod
    def setUpClass(cls):
        cls.results = {s.name: evaluate_scenario(render(s)) for s in named_scenarios()}

    def test_passersby_never_enter_the_confirmed_queue(self):
        result = self.results["passant_traverse"]
        self.assertEqual(result["false_positive_people"], 0)
        self.assertEqual(result["predicted_groups"], 0)

    def test_staff_is_never_counted(self):
        result = self.results["staff_dans_la_file"]
        self.assertEqual(result["false_positive_people"], 0)
        self.assertEqual(result["entries"]["predicted"], result["entries"]["expected"])

    def test_camera_cut_does_not_split_the_group(self):
        result = self.results["camera_deconnectee"]
        self.assertEqual(result["matched_groups"], 1)
        self.assertEqual(result["phantom_groups"], 0)

    def test_id_switch_keeps_one_group(self):
        result = self.results["changement_identifiant"]
        self.assertGreaterEqual(result["relinked_tracks"], 1)
        self.assertEqual(result["phantom_groups"], 0)
        self.assertEqual(result["matches"][0]["pred_size"], 3)

    def test_every_waiting_customer_is_confirmed(self):
        for name, result in self.results.items():
            self.assertEqual(result["waiting_confirmed"], result["waiting_people"], name)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class RoiDetectionTests(unittest.TestCase):
    def test_crop_covers_the_queue_zone_and_the_bodies_above_it(self):
        from services.roi_detection import queue_crop

        crop = queue_crop({"queue_polygon": [[0.3, 0.5], [0.55, 0.5], [0.55, 0.7], [0.3, 0.7]]}, 1280, 720)
        x1, y1, x2, y2 = crop
        self.assertLess(x1, 0.3 * 1280)
        self.assertGreater(x2, 0.55 * 1280)
        self.assertLess(y1, 0.5 * 720 - 0.1 * 720)  # extended upward for heads
        self.assertIsNone(queue_crop({"queue_polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}, 1280, 720))

    def test_merge_keeps_new_people_and_drops_duplicates_and_cut_boxes(self):
        from services.roi_detection import merge_detections

        full = np.array([[100, 100, 140, 200, 0.9, 0]], dtype=np.float32)
        crop_box = (80, 50, 480, 350)
        crop = np.array([
            [22, 52, 58, 148, 0.8, 0],    # same person as the full-frame box -> duplicate
            [200, 60, 230, 140, 0.6, 0],  # new small person -> kept
            [0, 100, 30, 200, 0.7, 0],    # touches the crop's left border -> dropped
        ], dtype=np.float32)
        merged = merge_detections(full, crop, crop_box, (720, 1280))
        self.assertEqual(len(merged), 2)
        self.assertTrue(np.allclose(merged[1, :4], [280, 110, 310, 190]))
