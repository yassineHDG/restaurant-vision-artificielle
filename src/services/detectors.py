"""Person detectors that the runtime can switch between.

* ``yolo``  - YOLO26n-pose from Ultralytics, delivered already trained on COCO.
* ``frcnn`` - torchvision Faster R-CNN (ResNet-50 FPN v2) whose detection head is
  trained by this project (scripts/train_frcnn.py) on CrowdHuman + CAVIAR.
  Only the backbone starts from ImageNet classification weights.

Both expose ``predict(frames, conf=..., ...) -> list[Results]`` with Ultralytics
``Results`` objects (``boxes`` = xyxy, conf, cls=0), so the tracker, the entrance
logic, the queue-zone zoom and supervision work unchanged. Faster R-CNN has no
keypoints: the dining room then treats every person as "unclassified" (kept),
exactly like YOLO does when a pose is not visible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

PERSON_NAMES = {0: "person"}
FRCNN_ARCH = "fasterrcnn_resnet50_fpn_v2"
DETECTOR_LABELS = {
    "yolo": "YOLO26n-pose (pré-entraîné COCO)",
    "frcnn": "Faster R-CNN (entraîné par nous)",
}


def build_frcnn(min_size: int = 640, max_size: int = 1088, pretrained_backbone: bool = True,
                detections_per_img: int = 300):
    """Faster R-CNN with an empty detection head (2 classes: background, person)."""
    from torchvision.models import ResNet50_Weights
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

    return fasterrcnn_resnet50_fpn_v2(
        weights=None,
        weights_backbone=ResNet50_Weights.IMAGENET1K_V1 if pretrained_backbone else None,
        num_classes=2,
        min_size=min_size,
        max_size=max_size,
        box_detections_per_img=detections_per_img,
    )


def save_frcnn_checkpoint(path, model, min_size, max_size, **extra) -> None:
    payload = {"arch": FRCNN_ARCH, "num_classes": 2, "min_size": int(min_size),
               "max_size": int(max_size), "model": model.state_dict()}
    payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def is_frcnn_path(path) -> bool:
    return Path(str(path)).name.lower().startswith("frcnn")


class FasterRCNNDetector:
    """Ultralytics-compatible wrapper around a trained torchvision Faster R-CNN."""

    kind = "frcnn"

    def __init__(self, checkpoint, device: str = "cuda:0", half: bool = True, min_size: int | None = None):
        if isinstance(checkpoint, (str, Path)):
            self.path = str(checkpoint)
            checkpoint = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        else:
            self.path = "<memory>"
        if checkpoint.get("arch") != FRCNN_ARCH:
            raise ValueError(f"Checkpoint is not a {FRCNN_ARCH} model: {checkpoint.get('arch')!r}")
        self.min_size = int(min_size or checkpoint.get("min_size", 640))
        self.max_size = int(checkpoint.get("max_size", round(self.min_size * 1.7)))
        self.model = build_frcnn(self.min_size, self.max_size, pretrained_backbone=False)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)
        self.half = bool(half and self.device.type == "cuda")
        self.names = dict(PERSON_NAMES)
        self.metrics = checkpoint.get("metrics", {})
        # threshold measured by scripts/finetune_frcnn.py (None = the site setting CONF)
        self.live_conf = checkpoint.get("live_conf")

    def _to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        tensor = torch.from_numpy(rgb).to(self.device, non_blocking=True)
        return tensor.permute(2, 0, 1).float().div_(255.0)

    @torch.inference_mode()
    def predict(self, source, conf: float = 0.25, iou: float | None = None, classes=None, **_ignored):
        """Same call shape as ``YOLO.predict``; imgsz/quantize/half/device are ignored
        (the model keeps the input size it was trained with)."""
        from ultralytics.engine.results import Results

        frames = source if isinstance(source, (list, tuple)) else [source]
        if classes is not None and 0 not in list(classes):
            return [Results(orig_img=f, path="", names=self.names, boxes=torch.zeros((0, 6))) for f in frames]
        heads = self.model.roi_heads
        heads.score_thresh = float(conf)
        if iou is not None:
            heads.nms_thresh = float(min(max(iou, 0.3), 0.7))
        tensors = [self._to_tensor(frame) for frame in frames]
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.half):
            outputs = self.model(tensors)
        results = []
        for frame, output in zip(frames, outputs):
            keep = output["labels"] == 1
            boxes = output["boxes"][keep].float()
            scores = output["scores"][keep].float()
            data = torch.cat([boxes, scores[:, None], torch.zeros_like(scores)[:, None]], dim=1).cpu()
            results.append(Results(orig_img=frame, path="", names=self.names, boxes=data))
        return results

    def __call__(self, source, **kwargs):
        return self.predict(source, **kwargs)


def usable_yolo_path(path) -> str:
    """Return ``path``, or the PyTorch weights of the same model when TensorRT cannot run.

    Windows Smart App Control sometimes blocks the TensorRT DLL ("An Application Control
    policy has blocked this file"). The protection is left alone: the same YOLO model is
    used in its PyTorch format (slower, same detections within FP16 rounding).
    """
    path = str(path)
    if not path.lower().endswith(".engine"):
        return path
    try:
        import tensorrt  # noqa: F401
        return path
    except (ImportError, OSError) as exc:
        engine = Path(path)
        stem = engine.stem
        while stem and not engine.with_name(f"{stem}.pt").is_file():
            stem = stem.rpartition("-")[0]  # yolo26n-pose-960-fp16 -> yolo26n-pose
        if not stem:
            raise
        fallback = str(engine.with_name(f"{stem}.pt"))
        print(f"TensorRT indisponible ({exc}). Repli sur {fallback}", flush=True)
        return fallback


def load_detector(path, device: str = "cuda:0", half: bool = True):
    """YOLO for Ultralytics weights / TensorRT engines, Faster R-CNN for ``frcnn*.pt``."""
    if is_frcnn_path(path):
        return FasterRCNNDetector(path, device=device, half=half)
    from ultralytics import YOLO

    return YOLO(usable_yolo_path(path))


def live_confidence(model, default: float) -> float:
    """Confidence used on the site: each model's own measured threshold, else ``default``."""
    value = getattr(model, "live_conf", None)
    return float(value) if isinstance(value, (int, float)) else float(default)


def detector_kind(model) -> str:
    return getattr(model, "kind", "yolo")
