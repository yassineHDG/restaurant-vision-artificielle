"""Automatic table proposals for the calibration page, with either model family.

* ``yolo``  - YOLO26x-seg (COCO): outlines the table, its legs are removed.
* ``maskrcnn`` - torchvision Mask R-CNN ResNet-50 FPN v2 (COCO): Faster R-CNN plus a branch
  that outlines each object. It is NOT the model we trained: ours only knows people.

Several frames of the live camera vote, so a table hidden for a moment by a waiter is
kept and a one-off false table is dropped. The result is a draft: nothing is applied
until a person saves it. Both models download on first use, then stay on disk.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

YOLO_TABLE = 60      # COCO index used by Ultralytics
COCO_TABLE = 67      # COCO category id used by torchvision
WORK_WIDTH = 640     # masks are compared at this width
MODEL_NAMES = {"yolo": "YOLO26x-seg (COCO)", "maskrcnn": "Mask R-CNN ResNet-50 (COCO)"}
CONFIDENCE = {"yolo": 0.20, "maskrcnn": 0.20}
MASK_RCNN_SIZE = 800  # 1200 was tried: fewer tables found on the terrace, no gain on Banyan
_lock = threading.Lock()


def table_top(mask: np.ndarray) -> np.ndarray:
    """Remove legs and thin parts from a table mask: keep the table top."""
    x, y, w, h = cv2.boundingRect(mask)
    size = max(3, int(0.22 * min(w, h)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    padded = cv2.copyMakeBorder(mask, 0, size, size, size, cv2.BORDER_REPLICATE)  # tables cut by the image edge
    opened = cv2.morphologyEx(padded, cv2.MORPH_OPEN, kernel)[: mask.shape[0], size: size + mask.shape[1]]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    if count < 2:
        return mask
    return (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def outline(mask: np.ndarray, max_points: int = 6) -> list[list[float]]:
    """Simple convex polygon (normalised) that a person can adjust by hand."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    length, ratio = cv2.arcLength(hull, True), 0.02
    points = cv2.approxPolyDP(hull, ratio * length, True)
    while len(points) > max_points and ratio < 0.15:
        ratio += 0.01
        points = cv2.approxPolyDP(hull, ratio * length, True)
    if len(points) < 3:
        return []
    height, width = mask.shape
    return [[round(float(x) / width, 6), round(float(y) / height, 6)] for x, y in points.reshape(-1, 2)]


def seating_zone(polygon: list[list[float]], aspect: float) -> list[list[float]]:
    """Where the guests of a table are: the chairs around the top. ``aspect`` = width / height."""
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    width = max(xs) - min(xs)
    clip = lambda value: round(min(1.0, max(0.0, value)), 6)  # noqa: E731
    left, right = clip(min(xs) - 0.2 * width), clip(max(xs) + 0.2 * width)
    top, bottom = clip(min(ys) - 0.35 * width * aspect), clip(max(ys) + 0.45 * width * aspect)
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    inter = int(np.logical_and(a, b).sum())
    return inter > 0.6 * min(int(a.sum()), int(b.sum()))


def merge(per_frame: list[list[tuple[np.ndarray, float]]], min_share: float = 0.5) -> list[dict]:
    """Group the same table across frames (and duplicates inside one), keep frequent ones."""
    groups: list[dict] = []
    found = [(conf, index, mask) for index, items in enumerate(per_frame) for mask, conf in items if mask.sum() > 0]
    for conf, index, mask in sorted(found, key=lambda item: -item[0]):
        for group in groups:
            if _same(group["mask"], mask):
                group["frames"].add(index)
                break
        else:
            groups.append({"mask": mask, "confidence": conf, "frames": {index}})
    needed = max(1, int(np.ceil(min_share * len(per_frame))))
    tables = []
    for group in groups:
        polygon = outline(group["mask"])
        if len(group["frames"]) >= needed and polygon:
            height, width = group["mask"].shape
            tables.append({"polygon": polygon, "counting_polygon": seating_zone(polygon, width / height),
                           "confidence": round(float(group["confidence"]), 3),
                           "seen_in": len(group["frames"])})
    # nearest tables first (bottom of the image), then left to right
    return sorted(tables, key=lambda t: (-round(max(p[1] for p in t["polygon"]), 1), t["polygon"][0][0]))


def _yolo_masks(frames, path: str, device: str):
    from ultralytics import YOLO

    model = YOLO(path)
    for frame in frames:
        height = round(frame.shape[0] * WORK_WIDTH / frame.shape[1])
        result = model.predict(frame, classes=[YOLO_TABLE], conf=CONFIDENCE["yolo"], imgsz=1280,
                               device=device, verbose=False)[0]
        items = []
        if result.masks is not None:
            for polygon, conf in zip(result.masks.xy, result.boxes.conf.tolist()):
                if len(polygon) < 3:
                    continue
                mask = np.zeros((height, WORK_WIDTH), np.uint8)
                cv2.fillPoly(mask, [np.int32(polygon * WORK_WIDTH / frame.shape[1])], 1)
                items.append((table_top(mask), conf))
        yield items


def _maskrcnn_masks(frames, device: str, min_size: int = MASK_RCNN_SIZE):
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                     min_size=min_size, max_size=2 * min_size)
    model.eval().to(device)
    for frame in frames:
        height = round(frame.shape[0] * WORK_WIDTH / frame.shape[1])
        image = torch.from_numpy(frame[:, :, ::-1].copy()).permute(2, 0, 1).to(device).float() / 255
        with torch.inference_mode():
            output = model([image])[0]
        items = []
        for mask, label, conf in zip(output["masks"], output["labels"].tolist(), output["scores"].tolist()):
            if label != COCO_TABLE or conf < CONFIDENCE["maskrcnn"]:
                continue
            small = cv2.resize(mask[0].float().cpu().numpy(), (WORK_WIDTH, height), interpolation=cv2.INTER_AREA)
            binary = (small > 0.5).astype(np.uint8)
            if binary.any():
                items.append((table_top(binary), conf))
        yield items


def grab_frames(read_jpeg, count: int = 8, pause: float = 1.2) -> list[np.ndarray]:
    """A few recent frames of the running camera."""
    frames = []
    for index in range(count):
        if index:
            time.sleep(pause)
        jpeg = read_jpeg()
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
        if frame is not None:
            frames.append(frame)
    return frames


def propose_tables(frames: list[np.ndarray], kind: str, yolo_path: str, device: str = "cpu") -> dict:
    """Draft of the tables seen by ``kind``. Raises RuntimeError when already running."""
    if kind not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {kind}")
    if not _lock.acquire(blocking=False):
        raise RuntimeError("Une détection des tables est déjà en cours.")
    try:
        import torch

        device = device if torch.cuda.is_available() else "cpu"
        device = f"cuda:{device}" if str(device).isdigit() else str(device)
        if kind == "yolo":
            Path(yolo_path).parent.mkdir(parents=True, exist_ok=True)
            per_frame = list(_yolo_masks(frames, yolo_path, device))
        else:
            per_frame = list(_maskrcnn_masks(frames, device))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"model": kind, "model_name": MODEL_NAMES[kind], "frames": len(frames),
                "tables": merge(per_frame), "requires_confirmation": True}
    finally:
        _lock.release()
