"""Run the entrance pipeline on one video and save tracks, metrics and an annotated MP4.

    # Dublin = passersby only -> negative test (no annotation needed)
    uv run python scripts/run_entrance_video.py --video videos/raw/dublin-03h00-03h10.mp4 `
        --out runs/entrance/dublin --save-video
    uv run python scripts/eval_entrance.py negative --tracks runs/entrance/dublin/tracks.jsonl

    # CAVIAR clip with immediate ground-truth evaluation
    uv run python scripts/run_entrance_video.py `
        --video data/datasets/caviar/raw/OneShopOneWait2front.mpg `
        --regions config/regions_caviar.json --gt data/datasets/caviar/raw/fosow2gt.xml `
        --out runs/entrance/fosow2 --tracker botsort --save-video
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--regions", default="", help="regions JSON (default: entrance camera of cameras.json)")
    parser.add_argument("--camera", default="entrance")
    parser.add_argument("--model", default="")
    parser.add_argument("--tracker", default="", choices=["", "bytetrack", "botsort"])
    parser.add_argument("--reid-model", default=None, help="e.g. yolo11n-cls.pt (BoT-SORT only)")
    parser.add_argument("--trajectory-model", default="", help="default: TRAJECTORY_MODEL_PATH from .env")
    parser.add_argument("--rules-only", action="store_true", help="ignore any trajectory classifier")
    parser.add_argument("--roi-zoom", choices=["on", "off"], default=None,
                        help="second detection pass on the queue zone (default: ENTRANCE_ROI_ZOOM in .env)")
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--conf", type=float, default=None, help="detection confidence (default: CONF in .env)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-half", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--gt", default="", help="CAVIAR XML to evaluate against")
    args = parser.parse_args(argv)

    from evaluation.video_runner import load_regions, run_video
    from services.trajectory_classifier import load_trajectory_classifier

    camera = load_regions(args.regions or None, args.camera)
    if args.rules_only:
        classifier = False
    else:
        classifier = load_trajectory_classifier(args.trajectory_model) if args.trajectory_model else None
    summary = run_video(
        args.video, args.out, camera,
        model_path=args.model or None,
        tracker_type=args.tracker or None,
        reid_model=args.reid_model,
        classifier=classifier,
        target_fps=args.fps,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        half=False if args.no_half else None,
        max_seconds=args.max_seconds,
        save_video=args.save_video,
        roi_zoom=None if args.roi_zoom is None else args.roi_zoom == "on",
    )
    printable = {key: value for key, value in summary.items() if key != "completed_groups"}
    printable["completed_groups"] = len(summary["completed_groups"])
    print(json.dumps(printable, indent=2))
    if args.gt:
        from public_datasets.caviar import evaluate_tracks_against_gt

        with (Path(args.out) / "tracks.jsonl").open(encoding="utf-8") as handle:
            frames = [json.loads(line) for line in handle if line.strip()]
        result = evaluate_tracks_against_gt(frames, Path(args.gt))
        (Path(args.out) / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
