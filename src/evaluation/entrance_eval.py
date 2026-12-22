"""Business metrics for the entrance camera on synthetic scenarios.

``evaluate_scenario`` replays a rendered scenario (see ``simulation.entrance_scenarios``)
through ``EntranceProcessor.analyze`` and compares it with the exact ground truth:

* queue count MAE per frame and frames where the queue is over-counted;
* per person: did a passerby / staff / direct entry ever get confirmed (false
  positive), was each waiting customer confirmed (recall);
* groups: matching by members, party size, wait-time error, seated / left outcome;
* entry line: entries / exits versus ground truth.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from services.entrance_processor import EntranceProcessor


def _processor(rendered: dict, classifier=None, overrides: dict | None = None) -> EntranceProcessor:
    camera = {"id": "entrance-sim", "role": "entrance", "regions": rendered["regions"]}
    # None means "rules only" here: never pick up TRAJECTORY_MODEL_PATH from .env silently
    processor = EntranceProcessor(camera, frame_rate=rendered["fps"],
                                  classifier=classifier if classifier is not None else False)
    processor.dwell_seconds = rendered.get("dwell_seconds", processor.dwell_seconds)
    for key, value in (overrides or {}).items():
        setattr(processor, key, value)
    return processor


def evaluate_scenario(rendered: dict, classifier=None, overrides: dict | None = None) -> dict:
    processor = _processor(rendered, classifier, overrides)
    width, height = rendered["width"], rendered["height"]
    gt = rendered["ground_truth"]
    track_to_gt: dict[int, int] = {}
    confirmed_gt: set[int] = set()
    group_members: dict[int, set[int]] = defaultdict(set)
    completed: list[dict] = []
    errors, over_counted = [], 0
    last_t = 0.0
    for frame in rendered["frames"]:
        people = []
        for person in frame["people"]:
            track_to_gt[int(person["track_id"])] = int(person["gt_id"])
            people.append(dict(person))
        stats = processor.analyze(people, frame["t"], width, height)
        last_t = frame["t"]
        error = stats["confirmed_queue_count"] - frame["expected_queue"]
        errors.append(abs(error))
        over_counted += int(error > 0)
        for track in stats["tracks"]:
            gt_id = track_to_gt.get(int(track["track_id"]))
            if gt_id is None:
                continue
            if track["queue_state"] == "confirmed":
                confirmed_gt.add(gt_id)
            if track["group_id"] is not None:
                group_members[int(track["group_id"])].add(gt_id)
        completed.extend(stats["completed_groups"])
    # close the groups that are still open at the end of the clip
    completed.extend(processor.finish(last_t))

    persons = {person["gt_id"]: person for person in gt["persons"]}
    waiting_ids = {pid for pid, person in persons.items() if person["kind"] == "waiting"
                   and person["queue_enter"] is not None}
    negatives = {pid for pid, person in persons.items() if person["kind"] != "waiting"}
    true_positive = len(waiting_ids & confirmed_gt)
    false_positive_ids = sorted(confirmed_gt & negatives)

    predicted_groups = []
    for group in completed:
        members = group_members.get(int(group["group_id"]), set())
        predicted_groups.append(dict(group, gt_members=sorted(members)))
    matches, used = [], set()
    for gt_group in gt["groups"]:
        gt_members = set(gt_group["members"])
        best, best_score = None, 0.0
        for index, predicted in enumerate(predicted_groups):
            if index in used:
                continue
            members = set(predicted["gt_members"])
            score = len(gt_members & members) / max(1, len(gt_members | members))
            if score > best_score:
                best, best_score = index, score
        if best is not None and best_score >= 0.5:
            used.add(best)
            predicted = predicted_groups[best]
            matches.append({
                "gt_group": gt_group["group"],
                "gt_size": gt_group["party_size"],
                "pred_size": predicted["party_size"],
                "gt_wait": gt_group["wait_seconds"],
                "pred_wait": predicted["wait_seconds"],
                "gt_outcome": gt_group.get("outcome"),
                "pred_outcome": predicted["outcome"],
                "jaccard": round(best_score, 3),
            })
    phantom_groups = [group for index, group in enumerate(predicted_groups) if index not in used]

    return {
        "name": rendered["name"],
        "frames": len(errors),
        "queue_count_mae": round(float(np.mean(errors)) if errors else 0.0, 4),
        "over_counted_frames": over_counted,
        "waiting_people": len(waiting_ids),
        "waiting_confirmed": true_positive,
        "false_positive_people": len(false_positive_ids),
        "false_positive_kinds": sorted({persons[pid]["kind"] for pid in false_positive_ids}),
        "gt_groups": len(gt["groups"]),
        "predicted_groups": len(predicted_groups),
        "matched_groups": len(matches),
        "phantom_groups": len(phantom_groups),
        "party_size_exact": sum(match["gt_size"] == match["pred_size"] for match in matches),
        "wait_abs_errors": [abs(match["gt_wait"] - match["pred_wait"]) for match in matches],
        "outcome_correct": sum(match["gt_outcome"] == match["pred_outcome"] for match in matches),
        "entries": {"expected": gt["entries"], "predicted": processor.entries},
        "exits": {"expected": gt["exits"], "predicted": processor.exits},
        "relinked_tracks": processor.relinked_tracks,
        "matches": matches,
    }


def summarize(results: list[dict]) -> dict:
    waiting = sum(item["waiting_people"] for item in results)
    confirmed = sum(item["waiting_confirmed"] for item in results)
    false_positive = sum(item["false_positive_people"] for item in results)
    precision = confirmed / max(1, confirmed + false_positive)
    recall = confirmed / max(1, waiting)
    gt_groups = sum(item["gt_groups"] for item in results)
    matched = sum(item["matched_groups"] for item in results)
    wait_errors = [value for item in results for value in item["wait_abs_errors"]]
    frames = sum(item["frames"] for item in results)
    return {
        "scenarios": len(results),
        "queue_count_mae": round(
            sum(item["queue_count_mae"] * item["frames"] for item in results) / max(1, frames), 4
        ),
        "waiting_precision": round(precision, 4),
        "waiting_recall": round(recall, 4),
        "waiting_f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
        "false_positive_people": false_positive,
        "group_recall": round(matched / max(1, gt_groups), 4),
        "phantom_groups": sum(item["phantom_groups"] for item in results),
        "party_size_accuracy": round(
            sum(item["party_size_exact"] for item in results) / max(1, matched), 4
        ),
        "outcome_accuracy": round(
            sum(item["outcome_correct"] for item in results) / max(1, matched), 4
        ),
        "wait_mae_seconds": round(float(np.mean(wait_errors)) if wait_errors else 0.0, 3),
        "entries_abs_error": sum(
            abs(item["entries"]["expected"] - item["entries"]["predicted"]) for item in results
        ),
        "relinked_tracks": sum(item["relinked_tracks"] for item in results),
    }
