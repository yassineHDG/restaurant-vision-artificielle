"""Compare trackers (and optional trajectory classifiers) on the downloaded CAVIAR clips.

For every clip x configuration: run detection + tracking + entrance logic, then score
against the XML ground truth (MOTA, IDF1, ID switches, passerby/waiting F1, FPS).
Results are aggregated on the TEST clips (fixed split, see public_datasets/caviar.py)
and written to data/benchmarks/caviar-benchmark-*.{json,md}.

    uv run python scripts/download_caviar.py --accept-license
    uv run python scripts/caviar_benchmark.py
    uv run python scripts/caviar_benchmark.py --configs bytetrack,botsort,botsort+reid `
        --trajectory-models models/trajectory_gbm.joblib --split all
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

RAW = ROOT / "data" / "datasets" / "caviar" / "raw"
CONFIGS = {
    "bytetrack": {"tracker_type": "bytetrack", "reid_model": ""},
    "botsort": {"tracker_type": "botsort", "reid_model": ""},
    "botsort+reid": {"tracker_type": "botsort", "reid_model": "yolo11n-cls.pt"},
}
METRICS = ["mota", "idf1", "num_switches", "precision", "recall", "waiting_precision",
           "waiting_recall", "waiting_f1", "stationary_count_mae", "processing_fps"]


def main(argv=None) -> int:
    from config import settings
    from evaluation.video_runner import load_regions, run_video
    from public_datasets.caviar import CLIPS, TEST_CLIPS, evaluate_tracks_against_gt
    from services.trajectory_classifier import load_trajectory_classifier

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--configs", default="bytetrack,botsort,botsort+reid")
    parser.add_argument("--trajectory-models", default="", help="comma-separated, each run with every config")
    parser.add_argument("--split", default="test", choices=["test", "train", "all"])
    parser.add_argument("--model", default="")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--conf", type=float, default=None, help="detection confidence (default: CONF in .env)")
    parser.add_argument("--tag", default="", help="label added to the system name (e.g. imgsz960)")
    parser.add_argument("--raw", default=str(RAW))
    parser.add_argument("--out", default=str(ROOT / "runs" / "caviar"))
    parser.add_argument("--json-out", default="", help="also write the payload to this path")
    args = parser.parse_args(argv)

    raw = Path(args.raw)
    clips = [name for name in CLIPS if (raw / f"{name}.mpg").exists() and (raw / CLIPS[name]).exists()]
    if args.split == "test":
        clips = [name for name in clips if name in TEST_CLIPS]
    elif args.split == "train":
        clips = [name for name in clips if name not in TEST_CLIPS]
    if not clips:
        print("Aucun clip trouvé. Lancez d'abord scripts/download_caviar.py --accept-license")
        return 2
    camera = load_regions(str(ROOT / "config" / "regions_caviar.json"))
    model_path = args.model or settings.MODEL_PATH
    from services.detectors import load_detector

    model = load_detector(model_path, device=settings.DEVICE, half=settings.HALF_PRECISION)
    classifiers = [("rule", False)] + [
        (Path(path).stem, load_trajectory_classifier(path))
        for path in [item.strip() for item in args.trajectory_models.split(",") if item.strip()]
    ]

    rows, details = [], {}
    for config_name in [item.strip() for item in args.configs.split(",") if item.strip()]:
        config = CONFIGS[config_name]
        for classifier_name, classifier in classifiers:
            system = f"{config_name} + {classifier_name}" + (f" [{args.tag}]" if args.tag else "")
            per_clip = []
            for clip in clips:
                out_dir = Path(args.out) / f"{config_name}__{classifier_name}{'__' + args.tag if args.tag else ''}".replace("+", "_") / clip
                print(f"[{system}] {clip}")
                summary = run_video(
                    raw / f"{clip}.mpg", out_dir, camera, model_path=model_path, model=model,
                    tracker_type=config["tracker_type"], reid_model=config["reid_model"],
                    classifier=classifier, target_fps=args.fps, imgsz=args.imgsz, conf=args.conf,
                    progress=False,
                )
                with (out_dir / "tracks.jsonl").open(encoding="utf-8") as handle:
                    frames = [json.loads(line) for line in handle if line.strip()]
                result = evaluate_tracks_against_gt(frames, raw / CLIPS[clip])["summary"]
                result["processing_fps"] = summary["processing_fps"]
                result["clip"] = clip
                per_clip.append(result)
            aggregate = {"system": system, "clips": len(per_clip)}
            for metric in METRICS:
                values = [item[metric] for item in per_clip if item.get(metric) is not None]
                if values:
                    aggregate[metric] = round(float(np.sum(values) if metric == "num_switches" else np.mean(values)), 4)
            rows.append(aggregate)
            details[system] = per_clip
            print("   ", json.dumps(aggregate))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bench = ROOT / "data" / "benchmarks"
    bench.mkdir(parents=True, exist_ok=True)
    payload = {"created_at": stamp, "split": args.split, "clips": clips, "model": str(model_path),
               "summary": rows, "per_clip": details}
    (bench / f"caviar-benchmark-{stamp}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    columns = ["system", "clips"] + METRICS
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(row.get(column, "")) for column in columns) + " |" for row in rows]
    markdown = (f"# Benchmark CAVIAR ({args.split}, {len(clips)} clips)\n\nModèle: `{model_path}`\n\n"
                + "\n".join(lines) + "\n\nMOTA/IDF1 moyens par clip, ID switches sommés. "
                "Attente = personne immobile >= 3 s (movement INACTIVE/ACTIVE dans le XML).\n")
    (bench / f"caviar-benchmark-{stamp}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
