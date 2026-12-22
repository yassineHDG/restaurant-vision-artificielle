import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import finetune_frcnn as ft  # noqa: E402
import prepare_empty_scenes as pes  # noqa: E402
from services.detectors import live_confidence  # noqa: E402


def row(gt, boxes, scores):
    return (np.asarray(gt, float).reshape(-1, 4), np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float))


class EmptySceneTests(unittest.TestCase):
    def test_moving_person_is_erased_and_rest_is_untouched(self):
        background = np.full((200, 300, 3), 90, np.uint8)
        frame = background.copy()
        frame[60:140, 100:130] = 220
        clean = pes.remove_moving(frame, background)
        self.assertLess(int(np.abs(clean.astype(int) - 90).max()), 3)

    def test_pasted_person_gets_a_matching_box(self):
        import random

        scene = np.full((720, 1280, 3), 80, np.uint8)
        cutout = np.zeros((200, 80, 4), np.uint8)
        cutout[:, :, :3] = 160
        cutout[:, :, 3] = 255
        box = pes.paste_person(scene, cutout, random.Random(1))
        ys, xs = np.nonzero((scene != 80).any(axis=2))
        self.assertAlmostEqual(box[0], xs.min(), delta=3)
        self.assertAlmostEqual(box[3], ys.max() + 1, delta=3)

    def test_invented_people_ignore_labelled_ones(self):
        rows = [row([[10, 10, 50, 90]], [[11, 11, 50, 90], [200, 10, 240, 90]], [0.9, 0.6]), row([], [], [])]
        self.assertEqual(ft.invented(rows, 0.25), 0.5)
        self.assertEqual(ft.invented(rows, 0.7), 0.0)
        self.assertEqual(ft.recall(rows, 0.25), 1.0)

    def test_threshold_rises_until_empty_scenes_are_clean(self):
        empty = [row([], [[0, 0, 9, 9]], [0.42])]
        people = [row([[0, 0, 40, 80]], [[0, 0, 40, 80]], [0.9])]
        self.assertEqual(ft.choose_threshold(empty, people), 0.45)
        weak = [row([[0, 0, 40, 80]], [[0, 0, 40, 80]], [0.33])]
        self.assertEqual(ft.choose_threshold(empty, weak), 0.3)  # never at the cost of real people

    def test_model_is_replaced_only_when_better(self):
        old = {"invented": 1.0, "terrace_recall": 0.8, "caviar_ap50": 0.9}
        self.assertTrue(ft.accept(old, {"invented": 0.1, "terrace_recall": 0.8, "caviar_ap50": 0.89})[0])
        self.assertFalse(ft.accept(old, {"invented": 0.8, "terrace_recall": 0.8, "caviar_ap50": 0.9})[0])
        self.assertFalse(ft.accept(old, {"invented": 0.1, "terrace_recall": 0.6, "caviar_ap50": 0.9})[0])
        self.assertFalse(ft.accept(old, {"invented": 0.1, "terrace_recall": 0.8, "caviar_ap50": 0.8})[0])

    def test_each_model_uses_its_own_threshold(self):
        self.assertEqual(live_confidence(SimpleNamespace(live_conf=0.55), 0.25), 0.55)
        self.assertEqual(live_confidence(SimpleNamespace(live_conf=None), 0.25), 0.25)
        self.assertEqual(live_confidence(object(), 0.25), 0.25)


if __name__ == "__main__":
    unittest.main()
