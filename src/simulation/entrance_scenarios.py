"""Synthetic entrance scenarios with exact ground truth.

The generator produces what the tracker would output (track ids, boxes, foot points)
for scripted people on a canonical entrance layout, with realistic noise: position
jitter, perspective-dependent box heights, detection drop-outs, tracker ID switches
and camera disconnections (after which every id changes, like a tracker reset).

Uses
----
* Deterministic named scenarios for the team (shared test data for the dashboard,
  statistics and the end-to-end demo path).
* Random scenarios with ground truth to evaluate ``EntranceProcessor`` without video.
* Labelled trajectories to train the passerby / waiting classifier.

CLI::

    python src/simulation/entrance_scenarios.py --out data/scenarios/entrance --random 20
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

WIDTH, HEIGHT = 1280, 720
FPS = 10.0

# Canonical layout (normalized). Street at the bottom, queue on the left in front of
# the door, restaurant interior at the top, entry line between queue and interior.
LAYOUT = {
    "queue_polygon": [[0.10, 0.42], [0.46, 0.42], [0.46, 0.76], [0.10, 0.76]],
    "transit_polygon": [
        [0.48, 0.36], [1.0, 0.36], [1.0, 1.0], [0.0, 1.0], [0.0, 0.79], [0.48, 0.79],
    ],
    "interior_polygon": [[0.10, 0.05], [0.46, 0.05], [0.46, 0.36], [0.10, 0.36]],
    "entry_line": [[0.12, 0.39], [0.44, 0.39]],
    "tables": [],
}
DOOR = (0.28, 0.33)
INSIDE = (0.28, 0.12)
QUEUE_BOX = (0.14, 0.47, 0.42, 0.72)  # x0, y0, x1, y1 where people stand


def box_height(y_norm: float) -> float:
    """Perspective: people lower in the image (closer) are taller."""
    return HEIGHT * (0.17 + 0.33 * y_norm)


def _inside(point, polygon) -> bool:
    x, y = point
    inside = False
    count = len(polygon)
    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        if (y1 > y) != (y2 > y):
            cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < cross:
                inside = not inside
    return inside


def _side(point, line):
    (ax, ay), (bx, by) = line
    return (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)


@dataclass
class Person:
    gt_id: int
    kind: str  # passerby | waiting | direct_entry | staff
    start: float
    plan: list  # ("walk", (x, y), speed_h_per_s) | ("stand", seconds)
    start_pos: tuple[float, float]
    role: str = "unknown"
    group: int | None = None
    disappear_inside: bool = False
    id_switch_at: list[float] = field(default_factory=list)


@dataclass
class Scenario:
    name: str
    duration: float
    people: list[Person]
    seed: int = 0
    gaps: list[tuple[float, float]] = field(default_factory=list)  # camera disconnections
    description: str = ""
    dining_events: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------- motion
def _simulate_path(person: Person, rng: random.Random, duration: float):
    """Return a list of (t, x, y, label) on the FPS grid in normalized coordinates."""
    dt = 1.0 / FPS
    t = person.start
    x, y = person.start_pos
    samples = []
    sway_x = sway_y = 0.0
    for action in person.plan:
        if action[0] == "walk":
            target, speed = action[1], action[2]
            label = "passerby"
            while t <= duration:
                h_norm = box_height(y) / HEIGHT
                step = speed * h_norm * dt  # normalized-y units, x scaled by aspect
                dx = (target[0] - x) * WIDTH / HEIGHT
                dy = target[1] - y
                distance = math.hypot(dx, dy)
                samples.append((t, x, y, label))
                t += dt
                if distance <= step:
                    x, y = target
                    break
                x += (dx / distance) * step * HEIGHT / WIDTH
                y += (dy / distance) * step
        else:
            seconds = action[1]
            end = t + seconds
            while t < end and t <= duration:
                h_norm = box_height(y) / HEIGHT
                sway_x = 0.85 * sway_x + rng.gauss(0, 0.02 * h_norm) * HEIGHT / WIDTH
                sway_y = 0.85 * sway_y + rng.gauss(0, 0.012 * h_norm)
                samples.append((t, x + sway_x, y + sway_y, "waiting"))
                t += dt
    return samples


def _visible(x, y, person: Person) -> bool:
    if not (-0.02 <= x <= 1.02 and 0.0 <= y <= 1.05):
        return False
    if person.disappear_inside and y < 0.16:
        return False
    return True


# ---------------------------------------------------------------------- builders
class _Builder:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.people: list[Person] = []
        self.next_gt = 1
        self.next_group = 1

    def _id(self):
        value = self.next_gt
        self.next_gt += 1
        return value

    def street_point(self, side: str):
        y = self.rng.uniform(0.84, 0.97)
        return (-0.02 if side == "left" else 1.02, y)

    def passerby(self, t, speed=None, through_queue=False, slow=False, window_stop=0.0):
        rng = self.rng
        side = rng.choice(["left", "right"])
        start = self.street_point(side)
        end = self.street_point("right" if side == "left" else "left")
        if slow:
            speed = speed or rng.uniform(0.32, 0.45)
        else:
            speed = speed or rng.uniform(0.6, 1.0)
        plan = []
        if through_queue:
            corner = (rng.uniform(0.30, 0.44), rng.uniform(0.62, 0.74))
            plan.append(("walk", corner, speed))
            if window_stop:
                # a short hesitation inside the queue zone, always below the dwell threshold
                plan.append(("stand", min(window_stop, 2.0)))
            plan.append(("walk", (rng.uniform(0.5, 0.7), rng.uniform(0.82, 0.9)), speed))
        elif window_stop:
            mid = (rng.uniform(0.55, 0.9), rng.uniform(0.80, 0.86))
            plan.append(("walk", mid, speed))
            plan.append(("stand", window_stop))
        plan.append(("walk", end, speed))
        self.people.append(Person(self._id(), "passerby", t, plan, start))

    def group(self, t, size, wait, outcome="seated", id_switch=False):
        """A party walks in together (shared speed and path, side by side), then spreads
        a little inside the queue zone, waits, and enters or leaves together."""
        rng = self.rng
        group_id = self.next_group
        self.next_group += 1
        x0, y0, x1, y1 = QUEUE_BOX
        anchor = (rng.uniform(x0 + 0.04, x1 - 0.04), rng.uniform(y0 + 0.03, y1 - 0.03))
        side = rng.choice(["left", "right"])
        street_y = rng.uniform(0.85, 0.95)
        approach = (rng.uniform(0.2, 0.4), rng.uniform(0.82, 0.88))
        speed = rng.uniform(0.6, 0.85)
        leave_side = rng.choice(["left", "right"])
        for member in range(size):
            h_norm = box_height(anchor[1]) / HEIGHT
            lateral = (member - (size - 1) / 2) * 0.45 * h_norm
            spot = (
                min(x1, max(x0, anchor[0] + (lateral + rng.uniform(-0.1, 0.1) * h_norm) * HEIGHT / WIDTH)),
                min(y1, max(y0, anchor[1] + rng.uniform(-0.1, 0.1) * h_norm)),
            )
            arrival = t + rng.uniform(0.0, 0.4)
            member_speed = speed * rng.uniform(0.97, 1.03)
            start = (-0.02 if side == "left" else 1.02, min(0.99, street_y + rng.uniform(-0.03, 0.03)))
            walk_in = (approach[0] + lateral * HEIGHT / WIDTH, approach[1] + rng.uniform(-0.01, 0.01))
            plan = [("walk", walk_in, member_speed), ("walk", spot, member_speed), ("stand", wait)]
            if outcome == "seated":
                plan += [("walk", DOOR, member_speed), ("walk", INSIDE, member_speed)]
                disappear = True
            else:
                plan += [("walk", (walk_in[0], 0.88), member_speed),
                         ("walk", (-0.02 if leave_side == "left" else 1.02, street_y), member_speed)]
                disappear = False
            switches = []
            if id_switch and member == 0:
                switches.append(arrival + 3.0 + wait * rng.uniform(0.3, 0.7))
            self.people.append(
                Person(self._id(), "waiting", arrival, plan, start, group=group_id,
                       disappear_inside=disappear, id_switch_at=switches)
            )
        return group_id

    def direct_entry(self, t):
        rng = self.rng
        speed = rng.uniform(0.6, 0.9)
        start = self.street_point(rng.choice(["left", "right"]))
        plan = [("walk", (rng.uniform(0.22, 0.36), 0.86), speed),
                ("walk", (rng.uniform(0.24, 0.32), 0.55), speed),
                ("walk", DOOR, speed), ("walk", INSIDE, speed)]
        self.people.append(Person(self._id(), "direct_entry", t, plan, start, disappear_inside=True))

    def staff(self, t, linger=0.0):
        rng = self.rng
        speed = rng.uniform(0.7, 1.0)
        out = (rng.uniform(0.2, 0.4), rng.uniform(0.6, 0.72))
        plan = [("walk", DOOR, speed), ("walk", out, speed)]
        if linger:
            plan.append(("stand", linger))
        plan += [("walk", DOOR, speed), ("walk", INSIDE, speed)]
        self.people.append(
            Person(self._id(), "staff", t, plan, INSIDE, role="staff", disappear_inside=True)
        )


# ---------------------------------------------------------------------- named
def named_scenarios() -> list[Scenario]:
    scenarios = []

    b = _Builder(random.Random(11))
    b.group(2.0, 3, 45.0, "seated")
    b.passerby(10.0)
    b.passerby(25.0)
    scenarios.append(Scenario(
        "groupe_attend", 70.0, b.people, 11,
        description="Un groupe de 3 attend ~45 s puis entre. Deux passants sur le trottoir.",
    ))

    b = _Builder(random.Random(12))
    b.passerby(1.0)
    b.passerby(4.0, through_queue=True)
    b.passerby(8.0, through_queue=True, slow=True)
    b.passerby(12.0, window_stop=4.0)
    b.passerby(15.0)
    scenarios.append(Scenario(
        "passant_traverse", 45.0, b.people, 12,
        description="Cinq passants dont un qui coupe la zone de file, un lent dans la zone "
        "et un qui s'arrête devant la vitrine hors file. La file confirmée doit rester à 0.",
    ))

    b = _Builder(random.Random(13))
    b.group(2.0, 2, 50.0, "seated")
    b.passerby(20.0)
    scenarios.append(Scenario(
        "camera_deconnectee", 70.0, b.people, 13, gaps=[(25.0, 31.0)],
        description="Un groupe de 2 attend; la caméra est coupée 6 s (25-31 s). Après la "
        "coupure le tracker repart avec de nouveaux identifiants.",
    ))

    b = _Builder(random.Random(14))
    b.group(1.0, 4, 32.0, "seated")
    b.group(6.0, 2, 40.0, "seated")
    scenarios.append(Scenario(
        "table_se_libere", 60.0, b.people, 14,
        description="Deux groupes (4 et 2) attendent. La table T-01 se libère à 30 s; le "
        "groupe de 4 entre vers 33 s, le groupe de 2 vers 46 s.",
        dining_events=[
            {"t": 30.0, "table_id": "T-01", "event": "table_freed", "next_state": "needs_cleaning"},
            {"t": 31.5, "table_id": "T-01", "event": "marked_ready"},
            {"t": 44.0, "table_id": "T-02", "event": "table_freed", "next_state": "needs_cleaning"},
        ],
    ))

    b = _Builder(random.Random(15))
    b.staff(2.0, linger=6.0)
    b.group(4.0, 2, 20.0, "seated")
    b.staff(14.0)
    scenarios.append(Scenario(
        "staff_dans_la_file", 45.0, b.people, 15,
        description="Un employé sort, reste 6 s dans la zone de file puis rentre. Il ne doit "
        "jamais être compté dans la file ni dans les entrées.",
    ))

    b = _Builder(random.Random(16))
    b.group(2.0, 2, 25.0, "abandon")
    b.direct_entry(8.0)
    b.direct_entry(30.0)
    scenarios.append(Scenario(
        "abandon_et_entree_directe", 55.0, b.people, 16,
        description="Un groupe abandonne après 25 s; deux clients entrent directement sans attendre.",
    ))

    b = _Builder(random.Random(17))
    b.group(2.0, 3, 40.0, "seated", id_switch=True)
    scenarios.append(Scenario(
        "changement_identifiant", 60.0, b.people, 17,
        description="Le tracker change l'identifiant d'une personne pendant l'attente; le "
        "temps d'attente ne doit pas repartir de zéro.",
    ))
    return scenarios


def random_scenario(seed: int, duration: float = 180.0) -> Scenario:
    rng = random.Random(seed)
    b = _Builder(rng)
    t = 1.0
    while t < duration - 20:
        roll = rng.random()
        if roll < 0.45:
            b.passerby(t, through_queue=rng.random() < 0.3, slow=rng.random() < 0.2,
                       window_stop=rng.choice([0.0, 0.0, 0.0, rng.uniform(1.0, 5.0)]))
        elif roll < 0.75:
            b.group(t, rng.choice([1, 2, 2, 3, 4]), rng.uniform(5.0, 60.0),
                    "seated" if rng.random() < 0.8 else "abandon",
                    id_switch=rng.random() < 0.25)
        elif roll < 0.87:
            b.direct_entry(t)
        else:
            b.staff(t, linger=rng.choice([0.0, rng.uniform(2.0, 8.0)]))
        t += rng.expovariate(1 / 6.0)
    gaps = []
    if rng.random() < 0.35:
        start = rng.uniform(30, duration - 30)
        gaps.append((start, start + rng.uniform(2.0, 8.0)))
    return Scenario(f"aleatoire_{seed:03d}", duration, b.people, seed, gaps=gaps,
                    description="Scénario aléatoire (passants, groupes, staff, coupures).")


# ---------------------------------------------------------------------- rendering
def render(scenario: Scenario, dwell_seconds: float = 3.0, noise: bool = True) -> dict:
    """Simulate tracker output and exact ground truth for a scenario."""
    rng = random.Random(scenario.seed * 7919 + 1)
    queue = LAYOUT["queue_polygon"]
    line = LAYOUT["entry_line"]
    interior = LAYOUT["interior_polygon"]
    centroid = (sum(p[0] for p in interior) / 4, sum(p[1] for p in interior) / 4)
    inside_sign = 1 if _side(centroid, line) >= 0 else -1

    def in_gap(t):
        return any(start <= t < end for start, end in scenario.gaps)

    frames: dict[int, list] = {}
    persons_gt, label_tracks = [], {}
    next_track = 1
    entries = exits = 0
    for person in scenario.people:
        path = _simulate_path(person, rng, scenario.duration)
        track_id = next_track
        next_track += 1
        switches = sorted(person.id_switch_at)
        hidden_until = -1.0
        last_gap_index = None
        queue_times = []
        prev = None
        crossed = []
        for t, x, y, label in path:
            if not _visible(x, y, person) or t >= scenario.duration:
                prev = None
                continue
            if prev is not None and person.role != "staff":
                if (_side(prev, line) * _side((x, y), line) < 0
                        and min(line[0][0], line[1][0]) <= x <= max(line[0][0], line[1][0])):
                    moving_in = _side((x, y), line) * inside_sign > 0
                    crossed.append(("in" if moving_in else "out", round(t, 2)))
            prev = (x, y)
            if person.kind == "waiting" and _inside((x, y), queue):
                queue_times.append(t)
            # tracker artefacts
            gap_index = next((i for i, (s, e) in enumerate(scenario.gaps) if s <= t < e), None)
            if gap_index is not None:
                last_gap_index = gap_index
                continue
            if last_gap_index is not None:
                track_id = next_track
                next_track += 1
                last_gap_index = None
            if switches and t >= switches[0]:
                switches.pop(0)
                track_id = next_track
                next_track += 1
                hidden_until = t + rng.uniform(0.3, 0.8)
            if t < hidden_until:
                continue
            if noise and rng.random() < 0.03:
                continue
            h = box_height(y) * (1 + (rng.gauss(0, 0.03) if noise else 0))
            px = x * WIDTH + (rng.gauss(0, 0.015 * h) if noise else 0)
            py = y * HEIGHT + (rng.gauss(0, 0.01 * h) if noise else 0)
            w = 0.38 * h
            frame_index = int(round(t * FPS))
            frames.setdefault(frame_index, []).append({
                "track_id": track_id,
                "xyxy": [round(px - w / 2, 1), round(py - h, 1), round(px + w / 2, 1), round(py, 1)],
                "center": [round(px, 1), round(py, 1)],
                "score": round(min(0.99, max(0.3, rng.gauss(0.82, 0.07))), 3),
                "role": person.role,
                "gt_id": person.gt_id,
                "gt_label": "waiting" if label == "waiting" else "passerby",
            })
            label_tracks.setdefault(track_id, {"gt_id": person.gt_id, "kind": person.kind,
                                               "role": person.role})
        for direction, _ in crossed:
            if direction == "in":
                entries += 1
            else:
                exits += 1
        persons_gt.append({
            "gt_id": person.gt_id,
            "kind": person.kind,
            "role": person.role,
            "group": person.group,
            "queue_enter": round(queue_times[0], 2) if queue_times else None,
            "queue_exit": round(queue_times[-1], 2) if queue_times else None,
            "crossings": crossed,
        })

    groups = {}
    for person, gt in zip(scenario.people, persons_gt):
        if person.group is None or gt["queue_enter"] is None:
            continue
        group = groups.setdefault(person.group, {"group": person.group, "members": [],
                                                 "start": gt["queue_enter"],
                                                 "end": gt["queue_exit"]})
        group["members"].append(person.gt_id)
        group["start"] = min(group["start"], gt["queue_enter"])
        group["end"] = max(group["end"], gt["queue_exit"])
    for person in scenario.people:
        if person.group in groups:
            group = groups[person.group]
            if group["end"] >= scenario.duration - 1.0:
                group["outcome"] = "in_queue_at_end"
            else:
                group["outcome"] = "seated" if person.disappear_inside else "left_queue"
    group_list = []
    for group in groups.values():
        group["party_size"] = len(group["members"])
        group["wait_seconds"] = round(group["end"] - group["start"], 2)
        group_list.append(group)

    frame_list = []
    last_frame = int(scenario.duration * FPS)
    for index in range(last_frame + 1):
        t = round(index / FPS, 2)
        if in_gap(t):
            continue
        expected = sum(
            1 for gt in persons_gt
            if gt["kind"] == "waiting" and gt["queue_enter"] is not None
            and gt["queue_enter"] + dwell_seconds <= t <= gt["queue_exit"]
        )
        frame_list.append({"t": t, "people": frames.get(index, []), "expected_queue": expected})

    return {
        "name": scenario.name,
        "description": scenario.description,
        "seed": scenario.seed,
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "duration": scenario.duration,
        "dwell_seconds": dwell_seconds,
        "regions": LAYOUT,
        "gaps": scenario.gaps,
        "dining_events": scenario.dining_events,
        "ground_truth": {
            "persons": persons_gt,
            "groups": sorted(group_list, key=lambda item: item["start"]),
            "entries": entries,
            "exits": exits,
            "tracks": {str(key): value for key, value in label_tracks.items()},
        },
        "frames": frame_list,
    }


def queue_timeline(rendered: dict, step_seconds: float = 1.0) -> dict:
    """Replay a scenario through EntranceProcessor and keep what the API would expose.

    One ``/api/queue``-shaped snapshot per ``step_seconds`` (without per-track details),
    plus every closed group and the scripted dining events: ready-made test data for the
    dashboard (member 3) and the statistics / CSV work (member 4).
    """
    from services.entrance_processor import EntranceProcessor

    processor = EntranceProcessor({"id": "entrance-sim", "role": "entrance", "regions": rendered["regions"]},
                                  frame_rate=rendered["fps"], classifier=False)
    snapshots, events = [], []
    next_snapshot = 0.0
    last_t = 0.0
    for frame in rendered["frames"]:
        stats = processor.analyze([dict(person) for person in frame["people"]], frame["t"],
                                  rendered["width"], rendered["height"])
        last_t = frame["t"]
        for group in stats["completed_groups"]:
            events.append(dict(group, t=frame["t"], event="group_closed"))
        if frame["t"] + 1e-9 >= next_snapshot:
            next_snapshot += step_seconds
            snapshot = {key: value for key, value in stats.items() if key not in {"tracks", "completed_groups"}}
            snapshot.update(t=frame["t"], state="running", expected_queue=frame["expected_queue"])
            snapshots.append(snapshot)
    for group in processor.finish(last_t):
        events.append(dict(group, t=last_t, event="group_closed"))
    events += [dict(item) for item in rendered.get("dining_events", [])]
    for gap_start, gap_end in rendered.get("gaps", []):
        events.append({"t": gap_start, "event": "camera_disconnected", "camera": "entrance"})
        events.append({"t": gap_end, "event": "camera_reconnected", "camera": "entrance"})
    return {
        "name": rendered["name"],
        "description": rendered["description"],
        "duration": rendered["duration"],
        "step_seconds": step_seconds,
        "ground_truth_groups": rendered["ground_truth"]["groups"],
        "snapshots": snapshots,
        "events": sorted(events, key=lambda item: item["t"]),
    }


def camera_config() -> dict:
    return {"id": "entrance-sim", "role": "entrance", "regions": LAYOUT}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="data/scenarios/entrance")
    parser.add_argument("--random", type=int, default=0, help="number of random scenarios")
    parser.add_argument("--no-timeline", action="store_true", help="skip the /api/queue timelines")
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenarios = named_scenarios() + [random_scenario(args.seed + i) for i in range(args.random)]
    index = []
    for scenario in scenarios:
        rendered = render(scenario)
        path = out / f"{scenario.name}.json"
        path.write_text(json.dumps(rendered), encoding="utf-8")
        entry = {"name": scenario.name, "file": path.name, "description": scenario.description,
                 "duration": scenario.duration, "groups": len(rendered["ground_truth"]["groups"])}
        if not args.no_timeline:
            timeline_path = out / f"{scenario.name}.queue.json"
            timeline_path.write_text(json.dumps(queue_timeline(rendered), indent=1, ensure_ascii=False),
                                     encoding="utf-8")
            entry["queue_timeline"] = timeline_path.name
        index.append(entry)
    (out / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(scenarios)} scénarios écrits dans {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
