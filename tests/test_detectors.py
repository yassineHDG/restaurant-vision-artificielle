import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from services.detectors import (  # noqa: E402
    FRCNN_ARCH,
    FasterRCNNDetector,
    build_frcnn,
    detector_kind,
    is_frcnn_path,
    save_frcnn_checkpoint,
)


class FasterRCNNDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = build_frcnn(min_size=256, max_size=448, pretrained_backbone=False)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "frcnn_test.pt"
        save_frcnn_checkpoint(cls.path, model, 256, 448, metrics={"ap50": 0.5})
        cls.detector = FasterRCNNDetector(cls.path, device="cpu")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_checkpoint_round_trip_keeps_input_size_and_metrics(self):
        self.assertEqual(self.detector.min_size, 256)
        self.assertEqual(self.detector.max_size, 448)
        self.assertEqual(self.detector.metrics["ap50"], 0.5)
        self.assertEqual(detector_kind(self.detector), "frcnn")

    def test_predict_returns_ultralytics_results_for_each_frame(self):
        frames = [np.full((240, 320, 3), 120, np.uint8), np.zeros((200, 300, 3), np.uint8)]
        results = self.detector.predict(frames, conf=0.0, iou=0.5, imgsz=960, quantize=16, verbose=False)
        self.assertEqual(len(results), 2)
        for frame, result in zip(frames, results):
            self.assertEqual(tuple(result.orig_shape), frame.shape[:2])
            self.assertEqual(result.boxes.data.shape[1], 6)
            self.assertTrue((result.boxes.cls == 0).all())
            self.assertIsNone(result.keypoints)
            self.assertEqual(result.names, {0: "person"})

    def test_single_frame_and_confidence_threshold(self):
        result = self.detector.predict(np.zeros((240, 320, 3), np.uint8), conf=0.999)[0]
        self.assertTrue((result.boxes.conf >= 0.999).all())

    def test_classes_without_person_return_no_boxes(self):
        result = self.detector.predict(np.zeros((240, 320, 3), np.uint8), conf=0.0, classes=[3])[0]
        self.assertEqual(len(result.boxes), 0)

    def test_rejects_foreign_checkpoint(self):
        with self.assertRaises(ValueError):
            FasterRCNNDetector({"arch": "yolo", "model": {}}, device="cpu")

    def test_path_dispatch(self):
        self.assertTrue(is_frcnn_path("models/frcnn_person.pt"))
        self.assertFalse(is_frcnn_path("models/yolo26n-pose-960-fp16.engine"))
        self.assertEqual(FRCNN_ARCH, "fasterrcnn_resnet50_fpn_v2")


class TensorRTFallbackTests(unittest.TestCase):
    def test_blocked_tensorrt_falls_back_to_pytorch_weights(self):
        from services.detectors import usable_yolo_path

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"tensorrt": None}):
            engine = Path(tmp) / "yolo26n-pose-960-fp16.engine"
            with self.assertRaises(ImportError):
                usable_yolo_path(engine)  # no PyTorch weights: the real error stays visible
            (Path(tmp) / "yolo26n-pose.pt").touch()
            self.assertEqual(usable_yolo_path(engine), str(Path(tmp) / "yolo26n-pose.pt"))
            self.assertEqual(usable_yolo_path("models/yolo26n-pose.pt"), "models/yolo26n-pose.pt")


class CrowdHumanParsingTests(unittest.TestCase):
    def test_keeps_visible_person_boxes_and_drops_ignored_and_masks(self):
        from prepare_person_dataset import _clip, parse_odgt_line

        record = {"gtboxes": [
            {"tag": "person", "vbox": [10, 20, 30, 60], "fbox": [5, 15, 40, 80], "extra": {}},
            {"tag": "person", "vbox": [0, 0, 50, 90], "extra": {"ignore": 1}},
            {"tag": "mask", "vbox": [0, 0, 50, 90]},
            {"tag": "person", "vbox": [0, 0, 20, 4], "extra": {}},  # too small
        ]}
        self.assertEqual(parse_odgt_line(record), [[10.0, 20.0, 40.0, 80.0]])
        self.assertEqual(_clip([[-5, -5, 30, 500]], 100, 200), [[0.0, 0.0, 30.0, 200.0]])


class RuntimeDetectorSwitchTests(unittest.TestCase):
    def _runtime(self):
        from multi_camera_runtime import MultiCameraRuntime

        runtime = object.__new__(MultiCameraRuntime)
        runtime.lock = threading.RLock()
        runtime.status = {"performance": {"detector": "yolo", "detector_ms": {}}}
        runtime.detectors = {"yolo": object()}
        runtime.active_detector = "yolo"
        runtime.detector_error = None
        return runtime

    def test_switch_requires_a_trained_checkpoint(self):
        from config import settings

        runtime = self._runtime()
        with mock.patch.object(settings, "FRCNN_MODEL_PATH", "models/does-not-exist-frcnn.pt"):
            with self.assertRaises(FileNotFoundError):
                runtime.set_detector("frcnn")
            self.assertEqual(runtime.active_detector, "yolo")
            info = runtime.set_detector("YOLO")
        self.assertEqual(info["active"], "yolo")
        self.assertFalse(info["detectors"][1]["ready"])
        with self.assertRaises(ValueError):
            runtime.set_detector("ssd")

    def test_switch_to_loaded_detector_and_timings(self):
        runtime = self._runtime()
        runtime.detectors["frcnn"] = object()
        info = runtime.set_detector("frcnn")
        self.assertEqual(info["active"], "frcnn")
        self.assertEqual(runtime.status["performance"]["detector"], "frcnn")
        runtime._record_detector_time("frcnn", 0.040)
        runtime._record_detector_time("frcnn", 0.020)
        self.assertAlmostEqual(runtime.get_detectors()["detectors"][1]["ms_per_frame"], 38.0)


if __name__ == "__main__":
    unittest.main()
