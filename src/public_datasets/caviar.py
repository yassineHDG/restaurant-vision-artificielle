"""CAVIAR (second set, Lisbon shopping centre, corridor front view) helpers.

* catalogue of the 26 front-view clips with their ground-truth XML names;
* CVML XML parser (``box`` with ``xc/yc/w/h`` as in the files, or ``x/y/w/h`` as in the
  grammar text; labels are matched case-insensitively);
* conversion of GT tracks into labelled trajectories (passerby / waiting) for training;
* evaluation of a ``run_entrance_video.py`` JSONL against the GT: MOT metrics (MOTA,
  IDF1, ID switches via ``motmetrics``) and per-person passerby / waiting F1.

Licence: CAVIAR data is public under Creative Commons BY-SA per the official page; the
CAVIAR project (EC IST-2001-37540) must be acknowledged. Videos are 384x288, 25 FPS.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE_URL = "https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA2"
FPS = 25.0
STATIONARY_MOVEMENTS = {"inactive", "active"}

# scenario -> ground-truth file (from the official page)
CLIPS = {
    "WalkByShop1front": "fwbs1gt.xml",
    "EnterExitCrossingPaths1front": "feecp1gt.xml",
    "EnterExitCrossingPaths2front": "feecp2gt.xml",
    "OneLeaveShop1front": "fols1gt.xml",
    "OneLeaveShop2front": "fols2gt.xml",
    "OneLeaveShopReenter1front": "folsr1gt.xml",
    "OneLeaveShopReenter2front": "folsr2gt.xml",
    "OneShopOneWait1front": "fosow1gt.xml",
    "OneShopOneWait2front": "fosow2gt.xml",
    "OneStopEnter1front": "fose1gt.xml",
    "OneStopEnter2front": "fose2gt.xml",
    "OneStopMoveEnter1front": "fosme1gt.xml",
    "OneStopMoveEnter2front": "fosme2gt.xml",
    "OneStopMoveNoEnter1front": "fosmne1gt.xml",
    "OneStopMoveNoEnter2front": "fosmne2gt.xml",
    "OneStopNoEnter1front": "fosne1gt.xml",
    "OneStopNoEnter2front": "fosne2gt.xml",
    "ShopAssistant1front": "fsa1gt.xml",
    "ShopAssistant2front": "fsa2gt.xml",
    "ThreePastShop1front": "f3ps1gt.xml",
    "ThreePastShop2front": "f3ps2gt.xml",
    "TwoEnterShop1front": "f2es1gt.xml",
    "TwoEnterShop2front": "f2es2gt.xml",
    "TwoEnterShop3front": "f2es3gt.xml",
    "TwoLeaveShop1front": "f2ls1gt.xml",
    "TwoLeaveShop2front": "f2ls2gt.xml",
}
# Fixed split by scenario so that no clip leaks between train and test.
TEST_CLIPS = {
    "OneShopOneWait2front", "EnterExitCrossingPaths2front", "OneStopNoEnter2front",
    "OneStopMoveNoEnter2front", "ThreePastShop2front", "TwoEnterShop3front",
    "ShopAssistant2front",
}


def clip_urls(name: str) -> dict:
    return {
        "video": f"{BASE_URL}/{name}/{name}.mpg",
        "ground_truth": f"{BASE_URL}/{name}/{CLIPS[name]}",
    }


def _text(element, tag: str) -> str:
    for child in element.iter():
        if child.tag.lower() == tag:
            return (child.text or "").strip().lower()
    return ""


def parse_ground_truth(path: Path) -> dict[int, list[dict]]:
    """Return ``{frame_number: [object, ...]}`` with xyxy boxes in pixels."""
    tree = ET.parse(path)
    frames: dict[int, list[dict]] = {}
    for frame in tree.getroot().iter("frame"):
        number = int(frame.get("number"))
        objects = []
        for obj in frame.iter("object"):
            box = obj.find("box")
            if box is None:
                continue
            attrs = {key.lower(): float(value) for key, value in box.attrib.items()}
            xc = attrs.get("xc", attrs.get("x"))
            yc = attrs.get("yc", attrs.get("y"))
            w, h = attrs.get("w"), attrs.get("h")
            if None in (xc, yc, w, h) or w <= 0 or h <= 0:
                continue
            objects.append({
                "id": int(obj.get("id")),
                "xyxy": [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2],
                "movement": _text(obj, "movement"),
                "role": _text(obj, "role"),
                "situation": _text(obj, "situation"),
                "context": _text(obj, "context"),
            })
        frames[number] = objects
    return frames


def gt_tracks(frames: dict[int, list[dict]], fps: float = FPS) -> dict[int, list[tuple]]:
    """``{gt_id: [(t, x_foot, y_foot, h, movement), ...]}`` sorted by time."""
    tracks: dict[int, list[tuple]] = defaultdict(list)
    for number in sorted(frames):
        for obj in frames[number]:
            x1, y1, x2, y2 = obj["xyxy"]
            tracks[obj["id"]].append((number / fps, (x1 + x2) / 2, y2, y2 - y1, obj["movement"]))
    return dict(tracks)


def frame_labels(track: list[tuple]) -> list[str]:
    """Per-point label: stationary movements are ``waiting``, anything else ``passerby``."""
    return ["waiting" if movement in STATIONARY_MOVEMENTS else "passerby" for *_, movement in track]


def longest_stationary(track: list[tuple]) -> float:
    best = current = 0.0
    previous_t = None
    for t, *_rest, movement in track:
        if movement in STATIONARY_MOVEMENTS and previous_t is not None:
            current += t - previous_t
        elif movement not in STATIONARY_MOVEMENTS:
            current = 0.0
        best = max(best, current)
        previous_t = t
    return best


def stationary_since(track: list[tuple], t: float) -> float | None:
    """Start time of the stationary run that covers ``t`` (``None`` if moving)."""
    run_start = None
    for point_t, *_rest, movement in track:
        if point_t > t + 1e-9:
            break
        if movement in STATIONARY_MOVEMENTS:
            run_start = point_t if run_start is None else run_start
        else:
            run_start = None
    return run_start


def _iou_matrix(gt_boxes, pred_boxes) -> np.ndarray:
    if not gt_boxes or not pred_boxes:
        return np.zeros((len(gt_boxes), len(pred_boxes)))
    a = np.asarray(gt_boxes, dtype=np.float64)[:, None, :]
    b = np.asarray(pred_boxes, dtype=np.float64)[None, :, :]
    width = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    height = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = width * height
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def evaluate_tracks_against_gt(
    frames_jsonl: list[dict], gt_path: Path, iou_threshold: float = 0.5, dwell_seconds: float = 3.0
) -> dict:
    """Compare predicted tracks (JSONL from run_entrance_video.py) with CAVIAR GT."""
    from scipy.optimize import linear_sum_assignment

    gt_frames = parse_ground_truth(gt_path)
    tracks = gt_tracks(gt_frames)
    waiting_gt = {gid for gid, track in tracks.items() if longest_stationary(track) >= dwell_seconds}
    try:
        import motmetrics as mm

        accumulator = mm.MOTAccumulator(auto_id=True)
    except Exception:  # pragma: no cover - optional dependency
        mm = accumulator = None

    matched_confirmed: dict[int, int] = defaultdict(int)
    matched_frames: dict[int, int] = defaultdict(int)
    count_errors = []
    for record in frames_jsonl:
        number = int(round(record["t"] * FPS))
        if number not in gt_frames:
            continue
        gt_objects = gt_frames[number]
        predictions = record["stats"]["tracks"]
        gt_boxes = [obj["xyxy"] for obj in gt_objects]
        pred_boxes = [track["xyxy"] for track in predictions]
        iou = _iou_matrix(gt_boxes, pred_boxes)
        if accumulator is not None:
            distance = np.where(iou >= iou_threshold, 1.0 - iou, np.nan)
            accumulator.update(
                [obj["id"] for obj in gt_objects],
                [track["track_id"] for track in predictions],
                distance,
            )
        if iou.size:
            rows, cols = linear_sum_assignment(-iou)
            for row, col in zip(rows, cols):
                if iou[row, col] < iou_threshold:
                    continue
                gid = gt_objects[row]["id"]
                matched_frames[gid] += 1
                if predictions[col]["queue_state"] == "confirmed":
                    matched_confirmed[gid] += 1
        expected = 0
        for obj in gt_objects:
            since = stationary_since(tracks[obj["id"]], record["t"])
            if since is not None and record["t"] - since >= dwell_seconds:
                expected += 1
        count_errors.append(abs(record["stats"]["confirmed_queue_count"] - expected))

    predicted_waiting = {gid for gid, count in matched_confirmed.items() if count > 0}
    evaluated = set(matched_frames)
    tp = len(predicted_waiting & waiting_gt)
    fp = len(predicted_waiting - waiting_gt)
    fn = len((waiting_gt & evaluated) - predicted_waiting)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    summary = {
        "gt_people": len(tracks),
        "gt_waiting_people": len(waiting_gt),
        "matched_people": len(evaluated),
        "waiting_tp": tp,
        "waiting_fp": fp,
        "waiting_fn": fn,
        "waiting_precision": round(precision, 4),
        "waiting_recall": round(recall, 4),
        "waiting_f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
        "stationary_count_mae": round(float(np.mean(count_errors)), 4) if count_errors else None,
        "evaluated_frames": len(count_errors),
    }
    if accumulator is not None:
        metrics = mm.metrics.create().compute(
            accumulator,
            metrics=["mota", "motp", "idf1", "num_switches", "num_fragmentations",
                     "precision", "recall", "mostly_tracked", "mostly_lost"],
            name="clip",
        )
        for key, value in metrics.loc["clip"].items():
            summary[key] = round(float(value), 4) if isinstance(value, float) else int(value)
    return {"summary": summary, "waiting_gt_ids": sorted(waiting_gt),
            "predicted_waiting_ids": sorted(predicted_waiting)}
