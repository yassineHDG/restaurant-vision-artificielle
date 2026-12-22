"""Layout-agnostic trajectory features shared by live inference, training and evaluation.

A trajectory is a sequence of foot points ``(t, x, y, h)`` in pixels, where ``h`` is the
person box height. Every spatial quantity is divided by the median box height, so the
same features work on CAVIAR (384x288), on a 1080p entrance camera and on synthetic
scenarios. No absolute position is used: zones are handled by the rule layer in
``EntranceProcessor``; the classifier only judges *how* a person moves
(``passerby`` = moving through, ``waiting`` = standing / lingering). Entering is
decided geometrically by the entry line, never by the classifier.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

CLASSES = ("passerby", "waiting")
CLASS_INDEX = {name: index for index, name in enumerate(CLASSES)}

WINDOW_SECONDS = 3.0
SEQUENCE_STEP_SECONDS = 0.1
SEQUENCE_LENGTH = int(round(WINDOW_SECONDS / SEQUENCE_STEP_SECONDS))
STATIONARY_SPEED = 0.25  # box heights per second
MIN_WINDOW_SECONDS = 0.8

FEATURE_NAMES = (
    "duration",
    "coverage",
    "mean_speed",
    "median_speed",
    "p90_speed",
    "max_speed",
    "speed_std",
    "stationary_ratio",
    "longest_stationary",
    "path_length",
    "net_displacement",
    "straightness",
    "heading_consistency",
    "mean_abs_vx",
    "mean_abs_vy",
    "height_change_rate",
    "mean_abs_accel",
)

SEQUENCE_CHANNELS = ("dx", "dy", "speed", "dlog_h", "mask")


@dataclass
class Trajectory:
    """Bounded per-track history of foot points."""

    maxlen: int = 400
    points: deque = field(default_factory=deque)

    def __post_init__(self):
        self.points = deque(self.points, maxlen=self.maxlen)

    def append(self, t: float, x: float, y: float, h: float) -> None:
        if self.points and t <= self.points[-1][0]:
            return
        self.points.append((float(t), float(x), float(y), max(1.0, float(h))))

    def window(self, seconds: float = WINDOW_SECONDS) -> np.ndarray:
        if not self.points:
            return np.empty((0, 4), dtype=np.float64)
        end = self.points[-1][0]
        selected = [point for point in self.points if point[0] >= end - seconds - 1e-9]
        return np.asarray(selected, dtype=np.float64)

    def between(self, start: float, end: float) -> np.ndarray:
        selected = [point for point in self.points if start - 1e-9 <= point[0] <= end + 1e-9]
        if not selected:
            return np.empty((0, 4), dtype=np.float64)
        return np.asarray(selected, dtype=np.float64)

    def __len__(self) -> int:
        return len(self.points)


def _as_array(points) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 4:
        return np.empty((0, 4), dtype=np.float64)
    order = np.argsort(array[:, 0], kind="stable")
    array = array[order]
    keep = np.concatenate([[True], np.diff(array[:, 0]) > 1e-9])
    return array[keep]


def window_features(
    points, window_seconds: float = WINDOW_SECONDS, expected_fps: float = 10.0
) -> np.ndarray | None:
    """Return the feature vector of the last ``window_seconds`` or ``None`` if too short."""
    array = _as_array(points)
    if len(array) < 3:
        return None
    end = array[-1, 0]
    array = array[array[:, 0] >= end - window_seconds - 1e-9]
    if len(array) < 3:
        return None
    duration = float(array[-1, 0] - array[0, 0])
    if duration < MIN_WINDOW_SECONDS:
        return None

    scale = float(np.median(array[:, 3]))
    t = array[:, 0]
    xy = array[:, 1:3] / scale
    dt = np.diff(t)
    steps = np.diff(xy, axis=0)
    step_length = np.linalg.norm(steps, axis=1)
    speed = step_length / dt
    velocity = steps / dt[:, None]

    stationary = speed < STATIONARY_SPEED
    longest = 0.0
    current = 0.0
    for is_still, step_dt in zip(stationary, dt):
        current = current + step_dt if is_still else 0.0
        longest = max(longest, current)

    path = float(step_length.sum())
    net = float(np.linalg.norm(xy[-1] - xy[0]))
    moving = step_length > 1e-6
    if moving.any():
        units = steps[moving] / step_length[moving, None]
        heading = float(np.linalg.norm(units.mean(axis=0)))
    else:
        heading = 0.0
    log_h = np.log(array[:, 3])
    height_rate = float((log_h[-1] - log_h[0]) / duration)
    if len(speed) >= 2:
        accel = np.abs(np.diff(speed)) / dt[1:]
        mean_accel = float(accel.mean())
    else:
        mean_accel = 0.0
    coverage = min(1.0, len(array) / max(1.0, duration * expected_fps + 1.0))

    features = np.array(
        [
            min(duration, window_seconds),
            coverage,
            float(speed.mean()),
            float(np.median(speed)),
            float(np.percentile(speed, 90)),
            float(speed.max()),
            float(speed.std()),
            float(stationary.mean()),
            longest,
            path,
            net,
            net / path if path > 1e-6 else 0.0,
            heading,
            float(np.abs(velocity[:, 0]).mean()),
            float(np.abs(velocity[:, 1]).mean()),
            height_rate,
            mean_accel,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def window_sequence(points, window_seconds: float = WINDOW_SECONDS) -> np.ndarray | None:
    """Resample the last window on a fixed 10 Hz grid for the GRU: shape (T, channels)."""
    array = _as_array(points)
    if len(array) < 3:
        return None
    end = array[-1, 0]
    array = array[array[:, 0] >= end - window_seconds - 1e-9]
    if len(array) < 3 or array[-1, 0] - array[0, 0] < MIN_WINDOW_SECONDS:
        return None
    scale = float(np.median(array[:, 3]))
    grid = end - SEQUENCE_STEP_SECONDS * np.arange(SEQUENCE_LENGTH)[::-1]
    valid = grid >= array[0, 0] - 1e-9
    x = np.interp(grid, array[:, 0], array[:, 1]) / scale
    y = np.interp(grid, array[:, 0], array[:, 2]) / scale
    log_h = np.log(np.interp(grid, array[:, 0], array[:, 3]))
    sequence = np.zeros((SEQUENCE_LENGTH, len(SEQUENCE_CHANNELS)), dtype=np.float32)
    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    sequence[:, 0] = dx
    sequence[:, 1] = dy
    sequence[:, 2] = np.hypot(dx, dy) / SEQUENCE_STEP_SECONDS
    sequence[:, 3] = np.diff(log_h, prepend=log_h[0])
    sequence[:, 4] = valid.astype(np.float32)
    first_valid = int(np.argmax(valid))
    sequence[: first_valid + 1, :4] = 0.0
    sequence[~valid, :4] = 0.0
    return np.nan_to_num(sequence)


def sliding_windows(
    points,
    labels,
    stride_seconds: float = 0.5,
    window_seconds: float = WINDOW_SECONDS,
    expected_fps: float = 10.0,
):
    """Yield ``(features, sequence, label)`` for windows ending every ``stride_seconds``.

    ``labels`` holds one class name per point; the window label is the label of the
    point that ends the window (the online decision the classifier must take).
    """
    rows = sorted(zip(points, labels), key=lambda row: float(row[0][0]))
    kept_points, kept_labels = [], []
    for point, label in rows:
        if kept_points and float(point[0]) <= kept_points[-1][0] + 1e-9:
            continue
        kept_points.append(tuple(float(value) for value in point))
        kept_labels.append(label)
    if len(kept_points) < 3:
        return
    array = np.asarray(kept_points, dtype=np.float64)
    next_end = array[0, 0] + MIN_WINDOW_SECONDS
    for index in range(len(array)):
        t = array[index, 0]
        if t + 1e-9 < next_end:
            continue
        next_end = t + stride_seconds
        prefix = array[: index + 1]
        label = kept_labels[index]
        if label not in CLASS_INDEX:
            continue
        features = window_features(prefix, window_seconds, expected_fps)
        sequence = window_sequence(prefix, window_seconds)
        if features is None or sequence is None:
            continue
        yield features, sequence, label
