"""Detector metrics independent of Ultralytics, so one-stage and two-stage pipelines are
scored with exactly the same code: COCO-style AP (101-point interpolation) per class at
IoU 0.50 and averaged over 0.50:0.95, plus TP/FP/FN and class-confusion counts."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, dtype=np.float64)[:, None, :]
    b = np.asarray(b, dtype=np.float64)[None, :, :]
    width = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    height = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = width * height
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def read_yolo_labels(label_path: Path, width: int, height: int) -> list[tuple[int, list[float]]]:
    """``[(class_id, [x1, y1, x2, y2]), ...]`` in pixels from a YOLO txt file."""
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, xc, yc, w, h = int(parts[0]), *map(float, parts[1:5])
        boxes.append((cls, [(xc - w / 2) * width, (yc - h / 2) * height,
                            (xc + w / 2) * width, (yc + h / 2) * height]))
    return boxes


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    envelope = np.concatenate([[0.0], precision, [0.0]])
    for index in range(len(envelope) - 2, -1, -1):
        envelope[index] = max(envelope[index], envelope[index + 1])
    recall = np.concatenate([[0.0], recall, [1.0]])
    points = np.linspace(0, 1, 101)
    values = [envelope[np.searchsorted(recall, point, side="left")] if point <= recall[-2] else 0.0
              for point in points]
    return float(np.mean(values))


def evaluate_detections(
    ground_truth: dict[str, list[tuple[int, list[float]]]],
    predictions: dict[str, list[tuple[int, float, list[float]]]],
    class_names: dict[int, str],
) -> dict:
    """``ground_truth[image] = [(cls, box)]``; ``predictions[image] = [(cls, score, box)]``."""
    per_class = {}
    for cls, name in class_names.items():
        gt_by_image = {image: np.asarray([box for c, box in boxes if c == cls]).reshape(-1, 4)
                       for image, boxes in ground_truth.items()}
        n_gt = sum(len(boxes) for boxes in gt_by_image.values())
        detections = sorted(
            ((image, score, box) for image, preds in predictions.items()
             for c, score, box in preds if c == cls),
            key=lambda item: -item[1],
        )
        aps = []
        for threshold in IOU_THRESHOLDS:
            used = {image: np.zeros(len(boxes), dtype=bool) for image, boxes in gt_by_image.items()}
            tp = np.zeros(len(detections))
            for index, (image, _, box) in enumerate(detections):
                gts = gt_by_image.get(image, np.empty((0, 4)))
                if len(gts) == 0:
                    continue
                ious = box_iou(np.asarray([box]), gts)[0]
                ious[used[image]] = -1
                best = int(np.argmax(ious))
                if ious[best] >= threshold:
                    used[image][best] = True
                    tp[index] = 1
            if n_gt == 0:
                aps.append(float("nan"))
                continue
            cumulative_tp = np.cumsum(tp)
            recall = cumulative_tp / n_gt
            precision = cumulative_tp / np.arange(1, len(detections) + 1) if len(detections) else np.array([])
            aps.append(_average_precision(recall, precision) if len(detections) else 0.0)
        per_class[name] = {
            "instances": int(n_gt),
            "predictions": len(detections),
            "ap50": round(aps[0], 4) if n_gt else None,
            "ap50_95": round(float(np.nanmean(aps)), 4) if n_gt else None,
        }
    valid = [value for value in per_class.values() if value["instances"]]
    return {
        "map50": round(float(np.mean([value["ap50"] for value in valid])), 4) if valid else 0.0,
        "map50_95": round(float(np.mean([value["ap50_95"] for value in valid])), 4) if valid else 0.0,
        "per_class": per_class,
        "confusion": class_confusion(ground_truth, predictions, class_names),
    }


def class_confusion(ground_truth, predictions, class_names, iou_threshold: float = 0.5,
                    score_threshold: float = 0.25) -> dict:
    """Matrix ``confusion[true][pred]`` with ``background`` for misses / false alarms."""
    names = list(class_names.values()) + ["background"]
    matrix = defaultdict(lambda: defaultdict(int))
    for image in set(ground_truth) | set(predictions):
        gts = ground_truth.get(image, [])
        preds = [p for p in predictions.get(image, []) if p[1] >= score_threshold]
        gt_boxes = np.asarray([box for _, box in gts]).reshape(-1, 4)
        pred_boxes = np.asarray([box for _, _, box in preds]).reshape(-1, 4)
        ious = box_iou(gt_boxes, pred_boxes)
        matched_gt, matched_pred = set(), set()
        pairs = sorted(((ious[i, j], i, j) for i in range(len(gts)) for j in range(len(preds))
                        if ious[i, j] >= iou_threshold), reverse=True)
        for _, i, j in pairs:
            if i in matched_gt or j in matched_pred:
                continue
            matched_gt.add(i)
            matched_pred.add(j)
            matrix[class_names[gts[i][0]]][class_names[preds[j][0]]] += 1
        for i, (cls, _) in enumerate(gts):
            if i not in matched_gt:
                matrix[class_names[cls]]["background"] += 1
        for j, (cls, _, _) in enumerate(preds):
            if j not in matched_pred:
                matrix["background"][class_names[cls]] += 1
    return {true: {pred: matrix[true][pred] for pred in names} for true in names}
