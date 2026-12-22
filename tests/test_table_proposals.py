import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from services import table_proposals as tp  # noqa: E402


def mask(x1, y1, x2, y2):
    out = np.zeros((360, 640), np.uint8)
    out[y1:y2, x1:x2] = 1
    return out


class TableProposalTests(unittest.TestCase):
    def test_legs_are_removed(self):
        table = mask(100, 100, 200, 140)
        table[140:200, 105:110] = 1
        table[140:200, 190:195] = 1
        ys = np.nonzero(tp.table_top(table))[0]
        self.assertLessEqual(ys.max(), 142)

    def test_table_cut_by_the_image_edge_is_kept(self):
        self.assertGreater(tp.table_top(mask(0, 300, 80, 360)).sum(), 0.9 * 80 * 60)

    def test_votes_between_frames_and_duplicates(self):
        a, b, ghost = mask(100, 100, 200, 150), mask(104, 102, 200, 150), mask(400, 50, 450, 90)
        tables = tp.merge([[(a, 0.8), (b, 0.3)], [(b, 0.7), (ghost, 0.9)], [(a, 0.6)]])
        self.assertEqual(len(tables), 1)
        self.assertEqual((tables[0]["confidence"], tables[0]["seen_in"]), (0.8, 3))

    def test_seating_zone_surrounds_the_table_and_stays_in_the_image(self):
        zone = tp.seating_zone([[0.0, 0.8], [0.3, 0.8], [0.3, 0.95], [0.0, 0.95]], 16 / 9)
        self.assertEqual(zone[0][0], 0.0)
        self.assertEqual(zone[2][1], 1.0)
        self.assertLess(zone[0][1], 0.8)
        self.assertGreater(zone[1][0], 0.3)

    def test_mask_rcnn_outlines_become_tables(self):
        import torch

        masks = torch.zeros(3, 1, 720, 1280)
        masks[0, 0, 200:300, 200:400] = 0.9
        masks[1, 0, 0:90, 0:90] = 0.9
        masks[2, 0, 200:260, 600:700] = 0.9

        class Fake(torch.nn.Module):
            def forward(self, images):
                return [{"masks": masks, "labels": torch.tensor([67, 1, 67]), "scores": torch.tensor([.9, .9, .1])}]

        with mock.patch("torchvision.models.detection.maskrcnn_resnet50_fpn_v2", return_value=Fake()):
            draft = tp.propose_tables([np.zeros((720, 1280, 3), np.uint8)] * 2, "maskrcnn", "unused")
        self.assertEqual(len(draft["tables"]), 1)
        xs = [p[0] for p in draft["tables"][0]["polygon"]]
        self.assertAlmostEqual(min(xs), 200 / 1280, delta=0.01)

    def test_route_saves_a_draft_but_not_the_calibration(self):
        import tempfile

        from fastapi.testclient import TestClient

        import main

        jpeg = cv2.imencode(".jpg", np.zeros((72, 128, 3), np.uint8))[1].tobytes()
        draft = {"model": "yolo", "tables": [], "requires_confirmation": True}
        client = TestClient(main.app)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(main, "CALIBRATION_DRAFT_PATH", Path(folder) / "draft.json"), \
                mock.patch.object(main, "save_camera_config") as save, \
                mock.patch.object(main, "get_calibration_frame", return_value=jpeg), \
                mock.patch.object(tp.time, "sleep"), \
                mock.patch.object(tp, "propose_tables", return_value=draft) as run:
            self.assertEqual(client.post("/api/calibration/table-proposals/yolo").status_code, 200)
            self.assertEqual(len(run.call_args.args[0]), 8)
            self.assertEqual(client.get("/api/calibration/table-proposals").json()["model"], "yolo")
            self.assertEqual(client.post("/api/calibration/table-proposals/other").status_code, 404)
            save.assert_not_called()
            with mock.patch.object(main, "get_calibration_frame", return_value=None):
                self.assertEqual(client.post("/api/calibration/table-proposals/yolo").status_code, 503)


if __name__ == "__main__":
    unittest.main()
