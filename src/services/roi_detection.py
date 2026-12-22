"""Detection zoom on the entrance queue zone.

People standing at the door are often small, far from the camera, partly occluded and
(at night) poorly lit: the full-frame detector misses many of them. The queue zone is
small, so it is cropped, upscaled by the detector (imgsz) and detected a second time;
the crop detections are shifted back to full-frame coordinates and merged with the
full-frame ones (duplicates removed), before tracking.

Only boxes go to the entrance tracker, so the merged result exposes ``.boxes`` only.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def queue_crop(regions: dict, width: int, height: int, side_margin: float = 0.15,
               top_extension: float = 0.8, bottom_margin: float = 0.10,
               min_size: int = 160) -> tuple[int, int, int, int] | None:
    """Pixel crop around the queue polygon, extended upward to include whole bodies.

    The polygon marks where *feet* stand, so heads are above it: the crop is extended
    upward by ``top_extension`` x the polygon height (at least 12 % of the frame).
    """
    polygon = regions.get("queue_polygon") or []
    if len(polygon) < 3:
        return None
    xs = [float(point[0]) for point in polygon]
    ys = [float(point[1]) for point in polygon]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if x1 - x0 >= 0.85 and y1 - y0 >= 0.85:
        return None  # the queue zone is (almost) the whole frame: nothing to zoom
    box_width, box_height = x1 - x0, y1 - y0
    left = max(0.0, x0 - side_margin * box_width)
    right = min(1.0, x1 + side_margin * box_width)
    top = max(0.0, y0 - max(top_extension * box_height, 0.12))
    bottom = min(1.0, y1 + bottom_margin * box_height)
    crop = [int(left * width), int(top * height), int(np.ceil(right * width)), int(np.ceil(bottom * height))]
    if crop[2] - crop[0] < min_size or crop[3] - crop[1] < min_size:
        center_x, center_y = (crop[0] + crop[2]) / 2, (crop[1] + crop[3]) / 2
        half = min_size / 2
        crop = [int(max(0, center_x - half)), int(max(0, center_y - half)),
                int(min(width, center_x + half)), int(min(height, center_y + half))]
    return tuple(crop)


def _boxes_array(result) -> np.ndarray:
    """``(N, 6)`` array ``x1, y1, x2, y2, conf, cls`` from an Ultralytics result."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    data = boxes.data
    data = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
    return np.asarray(data[:, :6], dtype=np.float32) if data.shape[1] >= 6 else np.zeros((0, 6), dtype=np.float32)


def _overlap(box, others):
    """IoU and 'containment' (intersection / smaller area) of ``box`` against ``others``."""
    if len(others) == 0:
        return np.zeros(0), np.zeros(0)
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    iou = inter / np.maximum(area + areas - inter, 1e-6)
    containment = inter / np.maximum(np.minimum(area, areas), 1e-6)
    return iou, containment


def merge_detections(full: np.ndarray, crop: np.ndarray, crop_box: tuple[int, int, int, int],
                     frame_shape: tuple[int, int], iou_threshold: float = 0.5,
                     containment_threshold: float = 0.8, edge_pixels: int = 4) -> np.ndarray:
    """Shift crop detections to frame coordinates and keep only the new people.

    Crop boxes cut by the crop border (a person half outside the crop) are dropped:
    the full-frame pass sees those people whole. A crop box that overlaps a full-frame
    box (IoU or containment) is the same person, and the more confident box is kept.
    """
    height, width = frame_shape
    cx1, cy1, cx2, cy2 = crop_box
    if len(crop):
        crop = crop.copy()
        crop[:, [0, 2]] += cx1
        crop[:, [1, 3]] += cy1
        cut = np.zeros(len(crop), dtype=bool)
        if cx1 > 0:
            cut |= crop[:, 0] <= cx1 + edge_pixels
        if cy1 > 0:
            cut |= crop[:, 1] <= cy1 + edge_pixels
        if cx2 < width:
            cut |= crop[:, 2] >= cx2 - edge_pixels
        if cy2 < height:
            cut |= crop[:, 3] >= cy2 - edge_pixels
        crop = crop[~cut]
    candidates = np.concatenate([full, crop]) if len(crop) else full
    order = np.argsort(-candidates[:, 4]) if len(candidates) else []
    kept: list[np.ndarray] = []
    for index in order:
        box = candidates[index]
        if kept:
            iou, containment = _overlap(box, np.stack(kept))
            if (iou >= iou_threshold).any() or (containment >= containment_threshold).any():
                continue
        kept.append(box)
    return np.stack(kept).astype(np.float32) if kept else np.zeros((0, 6), dtype=np.float32)


def merged_result(full_result, crop_result, crop_box, frame_shape):
    """Result-like object with merged ``.boxes`` for the entrance tracker."""
    from ultralytics.engine.results import Boxes

    data = merge_detections(_boxes_array(full_result), _boxes_array(crop_result), crop_box, frame_shape)
    import torch

    boxes = Boxes(torch.from_numpy(data), frame_shape)
    full_count = len(_boxes_array(full_result))
    return SimpleNamespace(boxes=boxes, orig_shape=frame_shape, roi_added=int(len(data) - full_count))
