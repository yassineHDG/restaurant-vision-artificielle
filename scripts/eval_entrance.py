"""Evaluate the entrance logic.

Modes
-----
synthetic   Replay synthetic scenarios with exact ground truth (no GPU, no video).
            Compares the rule baseline with optional trained classifiers.
negative    Run on a JSONL of tracks produced by run_entrance_video.py on a clip that
            contains ONLY passersby (e.g. dublin-03h00-03h10.mp4): every confirmed
            person / group is a false positive. No annotation needed.
caviar      Compare a run_entrance_video.py JSONL with CAVIAR XML ground truth:
            MOT metrics (MOTA, IDF1, ID switches) and passerby/waiting F1.

Examples (PowerShell, from the repo root)::

    uv run python scripts/eval_entrance.py synthetic --random 30
    uv run python scripts/eval_entrance.py synthetic --models models/trajectory_gbm.joblib,models/trajectory_gru.pt
    uv run python scripts/eval_entrance.py negative --tracks runs/entrance/dublin/tracks.jsonl
    uv run python scripts/eval_entrance.py caviar --tracks runs/entrance/fosow2/tracks.jsonl --gt data/datasets/caviar/raw/fosow2gt.xml
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluation.entrance_eval import evaluate_scenario, summarize  # noqa: E402
from simulation.entrance_scenarios import named_scenarios, random_scenario, render  # noqa: E402

BENCHMARK_DIR = ROOT / "data" / "benchmarks"


def _write_report(name: str, payload: dict, markdown: str) -> Path:
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = BENCHMARK_DIR / f"{name}-{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (BENCHMARK_DIR / f"{name}-{stamp}.md").write_text(markdown, encoding="utf-8")
    (BENCHMARK_DIR / f"{name}-latest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return json_path


def _table(rows: list[dict], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def run_synthetic(args) -> int:
    from services.trajectory_classifier import load_trajectory_classifier

    scenarios = named_scenarios() + [
        random_scenario(args.seed + index) for index in range(args.random)
    ]
    rendered = [render(scenario) for scenario in scenarios]
    # "rule_v0" reproduces the original behaviour (no grace, no re-linking, no gap
    # handling, no speed check, groups by time only) to measure the improvement.
    legacy = {"max_queue_speed": 0.0, "group_distance_ratio": 0.0, "relink_seconds": 0.0,
              "gap_seconds": 0.0, "exit_grace": 0.0}
    systems = [("rule_v0", None, legacy), ("rule", None, None)]
    for path in [item.strip() for item in (args.models or "").split(",") if item.strip()]:
        systems.append((Path(path).name, load_trajectory_classifier(path), None))

    payload = {"created_at": datetime.now().isoformat(timespec="seconds"), "mode": "synthetic",
               "seed": args.seed, "random": args.random, "systems": {}}
    summary_rows = []
    for name, classifier, overrides in systems:
        results = [evaluate_scenario(item, classifier=classifier, overrides=overrides) for item in rendered]
        summary = summarize(results)
        payload["systems"][name] = {"summary": summary, "scenarios": results}
        summary_rows.append(dict(summary, system=name))
        print(f"\n== {name} ==")
        for result in results[: len(named_scenarios())]:
            print(
                f"  {result['name']:<28} MAE={result['queue_count_mae']:.3f} "
                f"FP={result['false_positive_people']} groupes={result['matched_groups']}/"
                f"{result['gt_groups']} fantomes={result['phantom_groups']} "
                f"entrees={result['entries']['predicted']}/{result['entries']['expected']}"
            )
        print("  global:", json.dumps(summary, ensure_ascii=False))

    columns = ["system", "queue_count_mae", "waiting_precision", "waiting_recall", "waiting_f1",
               "false_positive_people", "group_recall", "phantom_groups", "party_size_accuracy",
               "wait_mae_seconds", "entries_abs_error"]
    markdown = (
        f"# Évaluation entrée — scénarios synthétiques\n\n{len(rendered)} scénarios "
        f"({len(named_scenarios())} nommés + {args.random} aléatoires, seed {args.seed}).\n\n"
        + _table(summary_rows, columns) + "\n"
    )
    path = _write_report("entrance-synthetic", payload, markdown)
    print(f"\nRapport: {path}")
    return 0


def _load_tracks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run_negative(args) -> int:
    frames = _load_tracks(Path(args.tracks))
    confirmed_tracks, group_ids, max_queue = set(), set(), 0
    queue_frames = 0
    for frame in frames:
        stats = frame["stats"]
        max_queue = max(max_queue, stats["confirmed_queue_count"])
        queue_frames += int(stats["confirmed_queue_count"] > 0)
        for track in stats["tracks"]:
            if track["queue_state"] == "confirmed":
                confirmed_tracks.add(track["track_id"])
            if track.get("group_id") is not None:
                group_ids.add(track["group_id"])
    duration = (frames[-1]["t"] - frames[0]["t"]) if len(frames) > 1 else 0.0
    minutes = max(duration / 60.0, 1e-9)
    tracks_seen = {track["track_id"] for frame in frames for track in frame["stats"]["tracks"]}
    last = frames[-1]["stats"] if frames else {}
    summary = {
        "clip": args.tracks,
        "duration_seconds": round(duration, 1),
        "tracks_seen": len(tracks_seen),
        "false_confirmed_people": len(confirmed_tracks),
        "false_groups": len(group_ids),
        "false_confirmed_per_minute": round(len(confirmed_tracks) / minutes, 3),
        "frames_with_false_queue_pct": round(100 * queue_frames / max(1, len(frames)), 2),
        "max_false_queue": max_queue,
        "false_entries": last.get("entries", 0),
        "classifier": last.get("classifier"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    markdown = "# Test négatif (passants uniquement)\n\n" + _table([summary], list(summary)) + "\n"
    print("Rapport:", _write_report("entrance-negative", summary, markdown))
    return 0


def run_caviar(args) -> int:
    from public_datasets.caviar import evaluate_tracks_against_gt

    result = evaluate_tracks_against_gt(
        _load_tracks(Path(args.tracks)), Path(args.gt), iou_threshold=args.iou,
        dwell_seconds=args.dwell,
    )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    markdown = "# Évaluation CAVIAR\n\n" + _table([result["summary"]], list(result["summary"])) + "\n"
    print("Rapport:", _write_report(f"entrance-caviar-{Path(args.gt).stem}", result, markdown))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Entrance evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    synthetic = commands.add_parser("synthetic")
    synthetic.add_argument("--random", type=int, default=30)
    synthetic.add_argument("--seed", type=int, default=1000)
    synthetic.add_argument("--models", default="", help="comma-separated trained classifiers")
    negative = commands.add_parser("negative")
    negative.add_argument("--tracks", required=True)
    caviar = commands.add_parser("caviar")
    caviar.add_argument("--tracks", required=True)
    caviar.add_argument("--gt", required=True)
    caviar.add_argument("--iou", type=float, default=0.5)
    caviar.add_argument("--dwell", type=float, default=3.0)
    args = parser.parse_args(argv)
    return {"synthetic": run_synthetic, "negative": run_negative, "caviar": run_caviar}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
