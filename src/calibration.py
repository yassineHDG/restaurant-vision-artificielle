"""Table proposals from the command line (the calibration page has a button for it).

Usage:
    uv run python src/calibration.py propose-tables --video videos/example.mp4 --model yolo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from config import PROJECT_ROOT, settings
from services.table_proposals import propose_tables
from youtube_stream import resolve_capture_source


def read_frames(video: str, samples: int) -> list[np.ndarray]:
    live = "://" in video
    capture = cv2.VideoCapture(resolve_capture_source(video), cv2.CAP_FFMPEG if live else cv2.CAP_ANY)
    if not capture.isOpened():
        raise SystemExit(f"Unable to open video: {video}")
    total = samples if live else max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    frames = []
    for index in np.linspace(0, total - 1, num=max(1, samples), dtype=int):
        if not live:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            frames.append(frame)
    capture.release()
    return frames


def main():
    parser = argparse.ArgumentParser(description="Restaurant Vision calibration")
    subparsers = parser.add_subparsers(dest="command", required=True)
    propose = subparsers.add_parser("propose-tables")
    propose.add_argument("--video", default=settings.DINING_VIDEO_PATH)
    propose.add_argument("--samples", type=int, default=6)
    propose.add_argument("--model", choices=["yolo", "maskrcnn"], default="yolo")
    propose.add_argument("--output", default=str(PROJECT_ROOT / "config" / "calibration_draft.json"))
    args = parser.parse_args()
    draft = propose_tables(read_frames(args.video, args.samples), args.model,
                           str(PROJECT_ROOT / settings.TABLE_MODEL_PATH), settings.DEVICE)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(draft, indent=2), encoding="utf-8")
    print(f"{len(draft['tables'])} tables -> {output}")


if __name__ == "__main__":
    main()
