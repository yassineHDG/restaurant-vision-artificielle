"""Record local clips from the live sources (dining + entrance) for reproducible benchmarks.

Live YouTube streams change every minute, so benchmarks and evaluations need fixed
files. Both cameras are recorded in parallel at their native frame rate.

    uv run python scripts/record_live.py --seconds 300
    -> videos/raw/dining-live-<date>-full.mp4 and videos/raw/entrance-live-<date>-full.mp4
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import settings  # noqa: E402
from youtube_stream import resolve_capture_source  # noqa: E402


def record(name: str, source: str, target: Path, seconds: float, results: dict) -> None:
    """Record ``seconds`` of *video time*, reconnecting when the live playlist runs out.

    OpenCV stops reading a live HLS playlist once it has consumed the segments it
    knows about (about 40 s on YouTube), so the stream is re-resolved and reopened
    until the clip is long enough. The file is renamed ``*-full.mp4`` only when it
    reaches 90 % of the requested duration.
    """
    try:
        is_live = "://" in source
        writer = None
        frames = 0
        fps = 25.0
        reconnects = 0
        started = time.monotonic()
        deadline = started + seconds * 3 + 60  # wall-clock safety limit
        while frames < seconds * fps and time.monotonic() < deadline:
            capture = cv2.VideoCapture(resolve_capture_source(source),
                                       cv2.CAP_FFMPEG if is_live else cv2.CAP_ANY)
            if not capture.isOpened():
                reconnects += 1
                time.sleep(3)
                continue
            if writer is None:
                detected = capture.get(cv2.CAP_PROP_FPS) or 25.0
                fps = detected if 1 <= detected <= 120 else 25.0
            while frames < seconds * fps:
                ok, frame = capture.read()
                if not ok:
                    break
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                writer.write(frame)
                frames += 1
            capture.release()
            if frames < seconds * fps:
                if not is_live:
                    break
                reconnects += 1
                print(f"{name}: {frames / fps:.0f}/{seconds:.0f} s, reconnexion {reconnects}", flush=True)
                # the first read bursts through already-buffered segments: wait until real
                # time catches up so the next playlist brings new footage, not duplicates
                ahead = frames / fps - (time.monotonic() - started)
                time.sleep(max(2.0, ahead))
        if writer is not None:
            writer.release()
        duration = frames / fps
        if duration >= 0.9 * seconds:
            final = target.with_name(target.stem + "-full.mp4")
            target.replace(final)
            target = final
        results[name] = f"{frames} images ({duration:.0f} s à {fps:.1f} FPS, {reconnects} reconnexions) -> {target}"
    except Exception as exc:  # report and keep the other camera going
        results[name] = f"erreur: {exc}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--dining", default=settings.DINING_VIDEO_PATH)
    parser.add_argument("--entrance", default=settings.ENTRANCE_VIDEO_PATH)
    parser.add_argument("--out", default=str(ROOT / "videos" / "raw"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    results: dict[str, str] = {}
    threads = []
    for name, source in (("dining", args.dining), ("entrance", args.entrance)):
        if not source:
            results[name] = "source vide"
            continue
        thread = threading.Thread(target=record, args=(name, source, out / f"{name}-live-{stamp}.mp4",
                                                       args.seconds, results))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    for name, message in results.items():
        print(f"{name}: {message}")
    return 0 if all(not message.startswith(("erreur", "impossible")) for message in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
