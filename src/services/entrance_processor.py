"""Entrance-camera tracking, staff exclusion, queue dwell, entry counting and groups.

Pipeline per frame (``analyze``), independent of any drawing so that synthetic
scenarios and offline evaluation can run it without images:

1. Track re-linking: a new track id that appears where a recently lost track
   disappeared inherits its queue timer and group (ByteTrack ID switches no longer
   reset the wait).
2. Queue presence with hysteresis: leaving the queue polygon for less than
   ``QUEUE_EXIT_GRACE_SECONDS`` (border jitter, short occlusion) keeps the timer.
3. Confirmation: dwell >= ``QUEUE_DWELL_SECONDS``. When a trajectory classifier is
   loaded it can confirm a clearly stationary person earlier, or veto a slow
   passerby who happens to cross the queue zone.
4. Groups are created only from *confirmed* customers and joined by entry time
   and spatial proximity (people standing together), so passersby never create
   phantom ``left_queue`` groups.
5. Directional counting on ``entry_line`` (entries / exits, staff excluded).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from cameras import scale_points
from config import settings
from operations_config import OperationsSettings, load_operations_settings
from services.person_roles import PersonRoleTracker
from services.trajectory import Trajectory


def _inside(point, polygon) -> bool:
    if len(polygon) < 3:
        return False
    contour = np.asarray(polygon, dtype=np.float32)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


def _smooth(values: np.ndarray, width: int = 5) -> np.ndarray:
    if len(values) < width:
        return values
    padded = np.pad(values, (width // 2, width - 1 - width // 2), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def _side(point, line) -> float:
    (ax, ay), (bx, by) = line
    return (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)


def _segments_intersect(p, q, a, b) -> bool:
    d1 = _side(p, (a, b))
    d2 = _side(q, (a, b))
    d3 = _side(a, (p, q))
    d4 = _side(b, (p, q))
    return (d1 * d2 < 0) and (d3 * d4 < 0)


@dataclass
class TrackState:
    track_id: int
    first_seen: float
    last_seen: float
    trajectory: Trajectory = field(default_factory=Trajectory)
    last_center: tuple[float, float] | None = None
    last_height: float = 1.0
    queue_entered: float | None = None
    last_inside_queue: float | None = None
    confirmed: bool = False
    vetoed: bool = False
    last_crossing: float | None = None
    crossed_in: bool = False
    crossed_out: bool = False
    role: str = "unknown"
    relinked_from: list[int] = field(default_factory=list)


class EntranceProcessor:
    def __init__(
        self,
        camera_config: dict,
        frame_rate: float | None = None,
        operations_settings: OperationsSettings | None = None,
        classifier=None,
    ):
        marker = camera_config.get("staff_marker", {})
        self.operations_settings = operations_settings or load_operations_settings()
        self.regions = camera_config.get("regions", {})
        self.dwell_seconds = settings.QUEUE_DWELL_SECONDS
        self.exit_grace = settings.QUEUE_EXIT_GRACE_SECONDS
        self.group_distance_ratio = settings.QUEUE_GROUP_DISTANCE_RATIO
        self.group_affinity = settings.QUEUE_GROUP_AFFINITY
        self.group_velocity_gap = settings.QUEUE_GROUP_VELOCITY_GAP
        self.relink_seconds = settings.TRACK_RELINK_SECONDS
        self.relink_distance_ratio = settings.TRACK_RELINK_DISTANCE_RATIO
        self.crossing_debounce = settings.ENTRY_LINE_DEBOUNCE_SECONDS
        self.wait_confirm_prob = settings.TRAJECTORY_WAIT_CONFIRM_PROB
        self.passerby_veto_prob = settings.TRAJECTORY_PASSERBY_VETO_PROB
        self.max_queue_speed = settings.QUEUE_MAX_SPEED
        self.early_confirm = settings.TRAJECTORY_EARLY_CONFIRM
        if classifier is None and settings.TRAJECTORY_MODEL_PATH:
            from services.trajectory_classifier import load_trajectory_classifier

            classifier = load_trajectory_classifier(settings.TRAJECTORY_MODEL_PATH)
        # classifier=False forces the rules only, whatever TRAJECTORY_MODEL_PATH says
        self.classifier = classifier or None
        self.role_tracker = PersonRoleTracker(
            frame_rate=frame_rate or settings.TARGET_FPS,
            hsv_lower=marker.get(
                "hsv_lower", settings.parse_hsv(settings.STAFF_MARKER_HSV_LOWER)
            ),
            hsv_upper=marker.get(
                "hsv_upper", settings.parse_hsv(settings.STAFF_MARKER_HSV_UPPER)
            ),
            minimum_ratio=marker.get(
                "minimum_ratio", settings.STAFF_MARKER_MIN_RATIO
            ),
        )
        self._tracks: dict[int, TrackState] = {}
        self._next_group_id = 1
        self._track_groups: dict[int, int] = {}
        self._groups: dict[int, dict] = {}
        self.entries = 0
        self.exits = 0
        self.staff_crossings = 0
        self.relinked_tracks = 0
        self.camera_gaps = 0
        self.gap_seconds = settings.CAMERA_GAP_SECONDS
        self._last_time: float | None = None
        self._frame_interval = 1.0 / float(frame_rate or settings.TARGET_FPS)
        self._geometry_cache: tuple | None = None

    # ------------------------------------------------------------------ geometry
    def _geometry(self, width: int, height: int) -> dict:
        key = (width, height, id(self.regions))
        if self._geometry_cache and self._geometry_cache[0] == key:
            return self._geometry_cache[1]
        queue_polygon = scale_points(self.regions.get("queue_polygon", []), width, height)
        transit_polygon = scale_points(self.regions.get("transit_polygon", []), width, height)
        interior_polygon = scale_points(self.regions.get("interior_polygon", []), width, height)
        entry_line = scale_points(self.regions.get("entry_line", []), width, height)
        inside_sign = 1.0
        if len(entry_line) == 2 and len(interior_polygon) >= 3:
            centroid = np.asarray(interior_polygon, dtype=np.float64).mean(axis=0)
            side = _side(centroid, entry_line)
            inside_sign = 1.0 if side >= 0 else -1.0
        geometry = {
            "queue": queue_polygon,
            "transit": transit_polygon,
            "interior": interior_polygon,
            "entry_line": entry_line if len(entry_line) == 2 else [],
            "inside_sign": inside_sign,
        }
        self._geometry_cache = (key, geometry)
        return geometry

    # ------------------------------------------------------------------ public API
    def process_result(self, frame, result, video_time: float, role_result=None):
        tracked_people = (
            self.role_tracker.update(result, frame, video_time)
            if role_result is None
            else self.role_tracker.update(
                result, frame, video_time, role_result=role_result
            )
        )
        height, width = frame.shape[:2]
        stats = self.analyze(tracked_people, video_time, width, height)
        annotated = self.draw(frame, tracked_people, stats)
        return annotated, stats

    def analyze(self, people: list[dict], video_time: float, width: int, height: int) -> dict:
        geometry = self._geometry(width, height)
        self._handle_camera_gap(video_time)
        seen_ids = {int(person["track_id"]) for person in people}
        self._relink_new_tracks(people, seen_ids, video_time)

        states = []
        for person in people:
            state = self._update_track(person, video_time, geometry)
            states.append((person, state))

        probabilities = self._classify(states)

        visible_tracks = []
        confirmed = uncertain = staff = 0
        active_group_tracks: dict[int, set[int]] = {}
        for (person, state), proba in zip(states, probabilities):
            center = state.last_center
            in_queue = state.queue_entered is not None
            in_transit = _inside(center, geometry["transit"])
            in_interior = _inside(center, geometry["interior"])
            dwell = max(0.0, video_time - state.queue_entered) if in_queue else 0.0
            role = person.get("role", "unknown")
            state.role = role

            queue_state = "outside"
            if role == "staff":
                staff += 1
                queue_state = "excluded_staff"
                state.confirmed = False
            elif in_queue:
                if not state.confirmed:
                    state.confirmed, state.vetoed = self._decide(dwell, proba, state)
                if state.confirmed:
                    role = "customer"
                    queue_state = "confirmed"
                    inside_now = state.last_inside_queue == video_time
                    if inside_now or not self._is_moving(state):
                        confirmed += 1
                elif state.vetoed:
                    queue_state = "passerby"
                else:
                    queue_state = "uncertain"
                    uncertain += 1
            else:
                state.confirmed = False
                state.vetoed = False
                if in_interior or state.crossed_in:
                    queue_state = "entering"
                elif in_transit:
                    queue_state = "passerby"

            group_id = self._track_groups.get(state.track_id)
            if state.confirmed and role != "staff":
                group_id = self._group_for_track(state, video_time)
                active_group_tracks.setdefault(group_id, set()).add(state.track_id)
            if group_id in self._groups and (in_interior or state.crossed_in):
                self._groups[group_id]["entered_interior"] = True

            visible_tracks.append(
                {
                    "track_id": state.track_id,
                    "role": role,
                    "queue_state": queue_state,
                    "dwell_seconds": round(dwell, 2),
                    "in_queue": in_queue,
                    "in_transit": in_transit,
                    "in_interior": in_interior,
                    "confidence": round(float(person.get("score", 0.0)), 4),
                    "group_id": group_id if group_id in self._groups else None,
                    "xyxy": [round(float(value), 1) for value in person["xyxy"]],
                    "center": [round(center[0] / max(1, width), 4), round(center[1] / max(1, height), 4)],
                    "prediction": max(proba, key=proba.get) if proba else None,
                    "probabilities": {key: round(value, 3) for key, value in proba.items()} if proba else None,
                    "relinked_from": list(state.relinked_from),
                }
            )
            history = person.get("history")
            if history is not None and hasattr(history, "queue_entered"):
                history.queue_entered = state.queue_entered

        self._prune(seen_ids, video_time)
        groups, completed_groups = self._update_groups(active_group_tracks, video_time)
        confirmed_groups = [
            group for group in groups if group["dwell_seconds"] >= self.dwell_seconds
        ]
        average_wait = (
            sum(group["dwell_seconds"] for group in confirmed_groups) / len(confirmed_groups)
            if confirmed_groups
            else 0.0
        )
        max_wait = max((group["dwell_seconds"] for group in confirmed_groups), default=0.0)
        return {
            "confirmed_queue_count": confirmed,
            "confirmed_group_count": len(confirmed_groups),
            "uncertain_queue_count": uncertain,
            "staff_visible": staff,
            "tracks": visible_tracks,
            "groups": groups,
            "completed_groups": completed_groups,
            "average_wait_seconds": round(average_wait, 2),
            "max_wait_seconds": round(max_wait, 2),
            "entries": self.entries,
            "exits": self.exits,
            "staff_crossings": self.staff_crossings,
            "relinked_tracks": self.relinked_tracks,
            "camera_gaps": self.camera_gaps,
            "classifier": self.classifier.name if self.classifier is not None else "rule",
            "calibration_required": len(geometry["queue"]) < 3,
        }

    # ------------------------------------------------------------------ tracks
    def _handle_camera_gap(self, video_time: float) -> None:
        """Treat a long pause between frames (disconnect, reconnect) as frozen time.

        Without this, every group would be closed as ``left_queue`` during a camera
        cut and reopened afterwards. Wait timers keep running (people are still
        waiting), but "last seen" clocks are shifted so grace periods and track
        re-linking behave as if the cut had not happened.
        """
        previous = self._last_time
        self._last_time = video_time
        if previous is None or self.gap_seconds <= 0:
            return
        elapsed = video_time - previous
        if elapsed <= self.gap_seconds:
            return
        offset = elapsed - self._frame_interval
        self.camera_gaps += 1
        for state in self._tracks.values():
            state.last_seen += offset
            if state.last_inside_queue is not None:
                state.last_inside_queue += offset
        for group in self._groups.values():
            group["last_seen"] += offset

    def _relink_new_tracks(self, people, seen_ids, video_time):
        if self.relink_seconds <= 0:
            return
        lost = [
            state
            for track_id, state in self._tracks.items()
            if track_id not in seen_ids
            and 0 < video_time - state.last_seen <= self.relink_seconds
            and state.last_center is not None
            and (state.queue_entered is not None or state.track_id in self._track_groups)
        ]
        if not lost:
            return
        new_people = [person for person in people if int(person["track_id"]) not in self._tracks]
        candidates = []
        for person in new_people:
            x1, y1, x2, y2 = person["xyxy"]
            person_height = max(1.0, float(y2) - float(y1))
            center = person["center"]
            for state in lost:
                distance = math.dist(center, state.last_center)
                limit = self.relink_distance_ratio * max(person_height, state.last_height)
                if distance <= limit:
                    candidates.append((distance, int(person["track_id"]), state))
        used_new, used_old = set(), set()
        for _, new_id, old_state in sorted(candidates, key=lambda item: item[0]):
            if new_id in used_new or old_state.track_id in used_old:
                continue
            used_new.add(new_id)
            used_old.add(old_state.track_id)
            old_id = old_state.track_id
            del self._tracks[old_id]
            old_state.relinked_from.append(old_id)
            old_state.track_id = new_id
            self._tracks[new_id] = old_state
            group_id = self._track_groups.pop(old_id, None)
            if group_id is not None:
                self._track_groups[new_id] = group_id
                group = self._groups.get(group_id)
                if group is not None:
                    group["members"].discard(old_id)
                    group["members"].add(new_id)
                    group["positions"].pop(old_id, None)
            self.relinked_tracks += 1

    def _update_track(self, person, video_time, geometry) -> TrackState:
        track_id = int(person["track_id"])
        x1, y1, x2, y2 = [float(value) for value in person["xyxy"]]
        center = (float(person["center"][0]), float(person["center"][1]))
        person_height = max(1.0, y2 - y1)
        state = self._tracks.get(track_id)
        if state is None:
            state = TrackState(track_id=track_id, first_seen=video_time, last_seen=video_time)
            self._tracks[track_id] = state

        previous = state.last_center
        if previous is not None and geometry["entry_line"]:
            self._count_crossing(state, previous, center, video_time, geometry, person.get("role"))

        state.trajectory.append(video_time, center[0], center[1], person_height)
        state.last_center = center
        state.last_height = person_height
        state.last_seen = video_time

        if _inside(center, geometry["queue"]):
            state.last_inside_queue = video_time
            if state.queue_entered is None:
                state.queue_entered = video_time
        elif state.queue_entered is not None:
            if state.last_inside_queue is None or video_time - state.last_inside_queue > self.exit_grace:
                state.queue_entered = None
                state.confirmed = False
                state.vetoed = False
        return state

    def _count_crossing(self, state, previous, center, video_time, geometry, role):
        line = geometry["entry_line"]
        if not _segments_intersect(previous, center, line[0], line[1]):
            return
        if state.last_crossing is not None and video_time - state.last_crossing < self.crossing_debounce:
            return
        state.last_crossing = video_time
        if role == "staff":
            self.staff_crossings += 1
            return
        moving_in = _side(center, line) * geometry["inside_sign"] > 0
        if moving_in:
            self.entries += 1
            state.crossed_in = True
            state.crossed_out = False
        else:
            self.exits += 1
            state.crossed_out = True
            state.crossed_in = False

    def _classify(self, states) -> list[dict | None]:
        if self.classifier is None or not states:
            return [None] * len(states)
        windows = [state.trajectory.window(self.classifier.window_seconds) for _, state in states]
        return self.classifier.predict_batch(windows)

    def _decide(self, dwell: float, proba: dict | None, state: TrackState | None = None) -> tuple[bool, bool]:
        """Return ``(confirmed, vetoed)`` for a non-staff person inside the queue.

        * classifier loaded: it vetoes a passerby (and, if TRAJECTORY_EARLY_CONFIRM,
          confirms a clearly stationary person after half the dwell time);
        * otherwise the rule needs the dwell time AND a low recent speed, so somebody
          walking slowly through the queue zone is not confirmed.
        """
        if proba is not None:
            if proba.get("passerby", 0.0) >= self.passerby_veto_prob:
                return False, True
            if (
                self.early_confirm
                and dwell >= self.dwell_seconds * 0.5
                and proba.get("waiting", 0.0) >= self.wait_confirm_prob
            ):
                return True, False
            return dwell >= self.dwell_seconds, False
        if dwell < self.dwell_seconds:
            return False, False
        if self.max_queue_speed > 0 and state is not None:
            speed = self._recent_speed(state)
            if speed is not None and speed > self.max_queue_speed:
                return False, True
        return True, False

    def _is_moving(self, state: TrackState) -> bool:
        speed = self._recent_speed(state, seconds=1.0)
        return speed is not None and speed > max(self.max_queue_speed, 0.35)

    @staticmethod
    def _recent_speed(state: TrackState, seconds: float = 1.5) -> float | None:
        """Median foot speed over the last ``seconds``, in box heights per second."""
        window = state.trajectory.window(seconds)
        if len(window) < 4:
            return None
        scale = float(np.median(window[:, 3]))
        steps = np.diff(window[:, 1:3], axis=0) / scale
        dt = np.diff(window[:, 0])
        speeds = np.linalg.norm(steps, axis=1) / np.maximum(dt, 1e-6)
        return float(np.median(speeds))

    def _prune(self, seen_ids, video_time):
        horizon = max(10.0, self.relink_seconds * 2)
        for track_id in [
            track_id
            for track_id, state in self._tracks.items()
            if track_id not in seen_ids and video_time - state.last_seen > horizon
        ]:
            del self._tracks[track_id]

    # ------------------------------------------------------------------ groups
    def _group_for_track(self, state: TrackState, video_time: float) -> int:
        """Attach a confirmed customer to a party.

        People of the same party walk in together, so the primary evidence is
        co-movement: the share of the approach window (5 s before entering the queue
        until 1 s after) during which the person stayed within
        ``QUEUE_GROUP_DISTANCE_RATIO`` box heights of a member. When too little
        history overlaps (re-linked track, occlusion) the decision falls back to
        entry time + current distance.
        """
        track_id = state.track_id
        existing = self._track_groups.get(track_id)
        if existing in self._groups:
            group = self._groups[existing]
            group["last_seen"] = video_time
            group["positions"][track_id] = (state.last_center, state.last_height)
            return existing

        entered_at = state.queue_entered if state.queue_entered is not None else video_time
        join_window = self.operations_settings.queue_group_join_seconds
        grace = self.operations_settings.queue_group_exit_grace_seconds
        best_group, best_score = None, 0.0
        for group in self._groups.values():
            if video_time - group["last_seen"] > grace:
                continue
            if min(abs(entered_at - group["created_at"]), abs(entered_at - group["last_entry"])) > join_window + 2.0:
                continue
            affinity = self._group_affinity(state, group, entered_at)
            if affinity is None:
                close = (
                    self.group_distance_ratio <= 0
                    or self._distance_to_group(state, group) <= self.group_distance_ratio * state.last_height
                )
                if close and abs(entered_at - group["last_entry"]) <= join_window:
                    score = 0.5
                else:
                    continue
            elif affinity >= self.group_affinity:
                score = affinity
            else:
                continue
            if score > best_score:
                best_group, best_score = group, score

        if best_group is not None:
            group_id = best_group["group_id"]
        else:
            group_id = self._next_group_id
            self._next_group_id += 1
            self._groups[group_id] = {
                "group_id": group_id,
                "created_at": float(entered_at),
                "last_seen": float(video_time),
                "members": set(),
                "positions": {},
                "entered_interior": False,
                "last_entry": float(entered_at),
            }
        group = self._groups[group_id]
        group["members"].add(track_id)
        group["positions"][track_id] = (state.last_center, state.last_height)
        group["last_seen"] = video_time
        group["created_at"] = min(group["created_at"], float(entered_at))
        group["last_entry"] = max(group["last_entry"], float(entered_at))
        self._track_groups[track_id] = group_id
        return group_id

    def _group_affinity(self, state: TrackState, group: dict, entered_at: float) -> float | None:
        """Best co-movement score with any member, or ``None`` without enough overlap."""
        if self.group_distance_ratio <= 0:
            return None
        start, end = entered_at - 5.0, entered_at + 1.0
        mine = state.trajectory.between(start, end)
        if len(mine) < 5:
            return None
        best = None
        for member_id in group["members"]:
            member = self._tracks.get(member_id)
            if member is None:
                continue
            other = member.trajectory.between(start, end)
            if len(other) < 5:
                continue
            lo, hi = max(mine[0, 0], other[0, 0]), min(mine[-1, 0], other[-1, 0])
            if hi - lo < 1.5:
                continue
            mask = (mine[:, 0] >= lo) & (mine[:, 0] <= hi)
            times = mine[mask, 0]
            ox = np.interp(times, other[:, 0], other[:, 1])
            oy = np.interp(times, other[:, 0], other[:, 2])
            oh = np.interp(times, other[:, 0], other[:, 3])
            distance = np.hypot(mine[mask, 1] - ox, mine[mask, 2] - oy)
            scale = (mine[mask, 3] + oh) / 2.0
            if len(times) < 5:
                continue
            # co-movement: close to each other AND moving the same way (or both still)
            mvx = np.gradient(_smooth(mine[mask, 1]), times) / scale
            mvy = np.gradient(_smooth(mine[mask, 2]), times) / scale
            ovx = np.gradient(_smooth(ox), times) / scale
            ovy = np.gradient(_smooth(oy), times) / scale
            velocity_gap = np.hypot(mvx - ovx, mvy - ovy)
            together = (distance <= self.group_distance_ratio * scale) & (
                velocity_gap <= self.group_velocity_gap
            )
            score = float(np.mean(together))
            best = score if best is None else max(best, score)
        return best

    @staticmethod
    def _distance_to_group(state: TrackState, group: dict) -> float:
        if not group["positions"] or state.last_center is None:
            return 0.0
        return min(math.dist(state.last_center, center) for center, _ in group["positions"].values())

    def _update_groups(
        self, active_group_tracks: dict[int, set[int]], video_time: float
    ) -> tuple[list[dict], list[dict]]:
        completed = []
        grace = self.operations_settings.queue_group_exit_grace_seconds
        for group_id, group in list(self._groups.items()):
            active = active_group_tracks.get(group_id, set())
            if active:
                group["last_seen"] = video_time
                for track_id in list(group["positions"]):
                    if track_id not in active:
                        group["positions"].pop(track_id, None)
                continue
            if video_time - group["last_seen"] < grace:
                continue
            entered = group["entered_interior"] or any(
                self._tracks.get(track_id) is not None and self._tracks[track_id].crossed_in
                for track_id in group["members"]
            )
            wait = max(0.0, group["last_seen"] - group["created_at"])
            completed.append(
                {
                    "group_id": group_id,
                    "party_size": len(group["members"]),
                    "wait_seconds": round(wait, 2),
                    "outcome": "seated" if entered else "left_queue",
                    "started_at": round(group["created_at"], 2),
                    "ended_at": round(group["last_seen"], 2),
                }
            )
            for track_id in group["members"]:
                self._track_groups.pop(track_id, None)
            del self._groups[group_id]

        visible = []
        for group_id, group in self._groups.items():
            active = active_group_tracks.get(group_id, set())
            if not active:
                continue
            visible.append(
                {
                    "group_id": group_id,
                    "party_size": len(group["members"]),
                    "active_people": len(active),
                    "dwell_seconds": round(max(0.0, video_time - group["created_at"]), 2),
                }
            )
        return visible, completed

    def finish(self, video_time: float) -> list[dict]:
        """Close every open group at the end of a clip (outcome ``in_queue_at_end``)."""
        completed = []
        for group_id, group in list(self._groups.items()):
            entered = group["entered_interior"] or any(
                self._tracks.get(track_id) is not None and self._tracks[track_id].crossed_in
                for track_id in group["members"]
            )
            ended_by_clip = video_time - group["last_seen"] <= self.operations_settings.queue_group_exit_grace_seconds
            completed.append(
                {
                    "group_id": group_id,
                    "party_size": len(group["members"]),
                    "wait_seconds": round(max(0.0, group["last_seen"] - group["created_at"]), 2),
                    "outcome": "seated" if entered else ("in_queue_at_end" if ended_by_clip else "left_queue"),
                    "started_at": round(group["created_at"], 2),
                    "ended_at": round(group["last_seen"], 2),
                }
            )
            for track_id in group["members"]:
                self._track_groups.pop(track_id, None)
            del self._groups[group_id]
        return completed

    # ------------------------------------------------------------------ drawing
    def draw(self, frame, people: list[dict], stats: dict):
        height, width = frame.shape[:2]
        geometry = self._geometry(width, height)
        annotated = frame.copy()
        for polygon, color, label in (
            (geometry["queue"], (29, 143, 122), "FILE"),
            (geometry["transit"], (143, 119, 76), "PASSAGE"),
            (geometry["interior"], (119, 80, 143), "INTERIEUR"),
        ):
            if len(polygon) >= 3:
                cv2.polylines(annotated, [np.asarray(polygon, dtype=np.int32)], True, color, 2)
                cv2.putText(
                    annotated, label, tuple(int(v) for v in polygon[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
                )
        line = geometry["entry_line"]
        if line:
            cv2.line(
                annotated, tuple(int(v) for v in line[0]), tuple(int(v) for v in line[1]),
                (230, 180, 55), 2,
            )

        colors = {
            "confirmed": (47, 153, 93),
            "uncertain": (52, 160, 230),
            "passerby": (150, 150, 150),
            "entering": (200, 120, 40),
            "excluded_staff": (184, 98, 54),
            "outside": (52, 97, 190),
        }
        for track in stats["tracks"]:
            x1, y1, x2, y2 = [int(value) for value in track["xyxy"]]
            color = colors.get(track["queue_state"], (52, 97, 190))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            face_bottom = min(y2, y1 + max(10, int((y2 - y1) * 0.25)))
            face = annotated[max(0, y1):face_bottom, max(0, x1):max(0, x2)]
            if face.size:
                annotated[max(0, y1):face_bottom, max(0, x1):max(0, x2)] = cv2.GaussianBlur(
                    face, (21, 21), 0
                )
            label = f"#{track['track_id']} {track['queue_state']}"
            if track["in_queue"] and track["role"] != "staff":
                label += f" {track['dwell_seconds']:.1f}s"
            if track["group_id"] is not None:
                label += f" G{track['group_id']}"
            cv2.putText(
                annotated, label, (x1, max(18, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2, cv2.LINE_AA,
            )

        summary = (
            f"File {stats['confirmed_queue_count']} | Groupes {stats['confirmed_group_count']} | "
            f"Entrees {stats['entries']} Sorties {stats['exits']} | {stats['classifier']}"
        )
        cv2.rectangle(annotated, (0, 0), (min(width, 12 + 8 * len(summary)), 26), (25, 25, 25), -1)
        cv2.putText(
            annotated, summary, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (240, 240, 240), 1, cv2.LINE_AA,
        )
        return annotated
