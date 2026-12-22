"""Rewind the analysed video: keeps the last minutes of annotated frames on disk.

The live page only ever shows the newest frame. This recorder keeps what the model
really drew (boxes, tables, counts) so a doubtful moment can be looked at again.
Frames are JPEGs appended to one file per minute; the oldest files are deleted, and
everything from the previous run is cleared at start-up. A slow disk drops replay
frames, never live ones.
"""

from __future__ import annotations

import queue
import threading
import time
from bisect import bisect_right
from collections import deque
from pathlib import Path

import cv2
import numpy as np

SEGMENT_SECONDS = 60


class ReplayRecorder:
    def __init__(self, folder: Path, minutes: float = 30, fps: float = 5, quality: int = 80):
        self.folder = Path(folder)
        self.keep_seconds = float(minutes) * 60
        self.interval = 1.0 / fps
        self.quality = int(quality)
        self.lock = threading.Lock()
        self.entries: deque = deque()   # (time, detector, file name, offset, size)
        self.last_added = float("-inf")
        self.pending: queue.Queue = queue.Queue(maxsize=8)
        self.handle = None
        self.segment_name = ""
        self.segment_start = float("-inf")
        self.error: str | None = None
        self.folder.mkdir(parents=True, exist_ok=True)
        for old in self.folder.glob("*.mjpg"):
            old.unlink(missing_ok=True)
        self.thread = threading.Thread(target=self._run, name=f"replay-{self.folder.name}", daemon=True)
        self.thread.start()

    def add(self, frame: np.ndarray, detector: str, now: float | None = None) -> None:
        """Called by the analysis loop: only queues the frame, never waits."""
        now = time.time() if now is None else now
        if now - self.last_added < self.interval * 0.95:
            return
        try:
            self.pending.put_nowait((now, detector, frame))
            self.last_added = now
        except queue.Full:
            pass

    def _run(self) -> None:
        while True:
            item = self.pending.get()
            if item is None:
                break
            try:
                self._write(*item)
            except Exception as exc:  # full disk...: the live view must go on
                self.error = f"{type(exc).__name__}: {exc}"
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def _write(self, now: float, detector: str, frame: np.ndarray) -> None:
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        if self.handle is None or now - self.segment_start >= SEGMENT_SECONDS:
            if self.handle is not None:
                self.handle.close()
            self.segment_name, self.segment_start = f"{int(now * 1000)}.mjpg", now
            self.handle = (self.folder / self.segment_name).open("wb")
        offset = self.handle.tell()
        self.handle.write(buffer.tobytes())
        self.handle.flush()
        with self.lock:
            self.entries.append((now, detector, self.segment_name, offset, len(buffer)))
        self._forget_old(now)

    def _forget_old(self, now: float) -> None:
        with self.lock:
            dropped = set()
            while self.entries and self.entries[0][0] < now - self.keep_seconds:
                dropped.add(self.entries.popleft()[2])
            if self.entries:
                dropped.discard(self.entries[0][2])
        for name in dropped - {self.segment_name}:
            try:
                (self.folder / name).unlink(missing_ok=True)
            except OSError:
                pass  # being read on Windows: cleared at the next start

    def info(self) -> dict:
        with self.lock:
            entries = list(self.entries)
        changes = []
        for moment, detector, *_ in entries:
            if not changes or changes[-1]["detector"] != detector:
                changes.append({"time": round(moment, 3), "detector": detector})
        return {"available": bool(entries), "frames": len(entries), "now": round(time.time(), 3),
                "start": round(entries[0][0], 3) if entries else None,
                "end": round(entries[-1][0], 3) if entries else None,
                "keep_minutes": round(self.keep_seconds / 60, 1), "detectors": changes, "error": self.error}

    def frame_at(self, moment: float):
        """(jpeg, time, detector) of the frame shown at ``moment``, or None."""
        with self.lock:
            if not self.entries:
                return None
            times = [entry[0] for entry in self.entries]
            entry = self.entries[max(0, bisect_right(times, moment + 0.001) - 1)]
        try:
            with (self.folder / entry[2]).open("rb") as handle:
                handle.seek(entry[3])
                return handle.read(entry[4]), entry[0], entry[1]
        except OSError:  # deleted meanwhile
            return None

    def close(self) -> None:
        try:
            self.pending.put(None, timeout=2)
        except queue.Full:
            return
        self.thread.join(timeout=3)
