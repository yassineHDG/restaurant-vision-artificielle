"""Compare two run_entrance_video.py runs (without / with the queue-zone detection zoom).

Counts, per analysed frame, the people whose feet are inside the queue polygon, the
distinct tracks seen in the zone, and the confirmed queue; then saves side-by-side
frames (annotated.mp4 of both runs) for a visual check that added boxes are people.

    uv run python scripts/compare_roi.py --off runs/entrance/roi-off --on runs/entrance/roi-on
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def inside(point, polygon) -> bool:
    return cv2.pointPolygonTest(np.asarray(polygon, dtype=np.float32), (float(point[0]), float(point[1])), False) >= 0


def summarize(run: Path, polygon_norm) -> dict:
    frames = [json.loads(line) for line in (run / "tracks.jsonl").open(encoding="utf-8") if line.strip()]
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    capture = cv2.VideoCapture(summary["video"])
    width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    capture.release()
    polygon = [[x * width, y * height] for x, y in polygon_norm]
    per_frame, people, tracks = [], [], set()
    for frame in frames:
        in_zone = [t for t in frame["stats"]["tracks"] if inside(((t["xyxy"][0] + t["xyxy"][2]) / 2, t["xyxy"][3]), polygon)]
        per_frame.append(len(in_zone))
        people.append(len(frame["stats"]["tracks"]))
        tracks.update(t["track_id"] for t in in_zone)
    confirmed = [frame["stats"]["confirmed_queue_count"] for frame in frames]
    return {
        "run": str(run),
        "frames": len(frames),
        "people_tracked_mean": round(float(np.mean(people)), 2),
        "people_in_queue_zone_mean": round(float(np.mean(per_frame)), 2),
        "people_in_queue_zone_max": int(max(per_frame, default=0)),
        "distinct_tracks_in_queue_zone": len(tracks),
        "confirmed_queue_mean": round(float(np.mean(confirmed)), 2),
        "confirmed_queue_max": int(max(confirmed, default=0)),
        "processing_fps": summary["processing_fps"],
        "roi_people_added_per_frame": summary.get("roi_people_added_per_frame"),
    }


def side_by_side(off: Path, on: Path, out: Path, samples: int = 6) -> list[str]:
    a, b = cv2.VideoCapture(str(off / "annotated.mp4")), cv2.VideoCapture(str(on / "annotated.mp4"))
    total = int(min(a.get(cv2.CAP_PROP_FRAME_COUNT), b.get(cv2.CAP_PROP_FRAME_COUNT)))
    written = []
    out.mkdir(parents=True, exist_ok=True)
    for index in np.linspace(total * 0.1, total * 0.9, samples).astype(int):
        a.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        b.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok_a, frame_a = a.read()
        ok_b, frame_b = b.read()
        if not (ok_a and ok_b):
            continue
        cv2.putText(frame_a, "SANS zoom", (10, frame_a.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(frame_b, "AVEC zoom", (10, frame_b.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)
        target = out / f"compare_{index:05d}.jpg"
        cv2.imwrite(str(target), np.hstack([frame_a, frame_b]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        written.append(str(target))
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--off", required=True)
    parser.add_argument("--on", required=True)
    parser.add_argument("--camera", default="entrance")
    args = parser.parse_args(argv)
    config = json.loads((ROOT / "config" / "cameras.json").read_text(encoding="utf-8"))
    camera = next(item for item in config["cameras"] if item["id"] == args.camera)
    polygon = camera["regions"]["queue_polygon"]
    off, on = summarize(Path(args.off), polygon), summarize(Path(args.on), polygon)
    images = side_by_side(Path(args.off), Path(args.on), Path(args.on) / "comparison")
    keys = [k for k in off if k != "run"]
    lines = ["# Zoom de détection sur la zone de file", "", "| mesure | sans zoom | avec zoom |", "|---|---|---|"]
    lines += [f"| {k} | {off[k]} | {on[k]} |" for k in keys]
    lines += ["", f"Images côte à côte: {Path(args.on) / 'comparison'}"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bench = ROOT / "data" / "benchmarks"
    bench.mkdir(parents=True, exist_ok=True)
    (bench / f"roi-zoom-{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (bench / f"roi-zoom-{stamp}.json").write_text(json.dumps({"off": off, "on": on, "images": images}, indent=2), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
