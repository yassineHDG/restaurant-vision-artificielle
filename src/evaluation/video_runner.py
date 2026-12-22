"""Run detection + tracking + entrance logic on one video file, offline and measured.

Outputs, in ``out_dir``:

* ``tracks.jsonl``   one line per analysed frame: ``{"t", "frame_index", "stats"}``;
* ``summary.json``   throughput (FPS, latency p50/p95), VRAM peak, final counters,
                     closed groups, configuration;
* ``annotated.mp4``  optional, the annotated stream (``save_video=True``).

Used by ``scripts/run_entrance_video.py`` and ``scripts/caviar_benchmark.py``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from config import CAMERAS_CONFIG_PATH, settings
from services.entrance_processor import EntranceProcessor
from services.person_roles import PersonRoleTracker


def load_regions(regions: str | None, camera_id: str = "entrance") -> dict:
    """Regions from a JSON file, or the camera ``camera_id`` of config/cameras.json."""
    if regions:
        data = json.loads(Path(regions).read_text(encoding="utf-8"))
        if "regions" in data:
            return {"id": data.get("id", "video"), "role": "entrance", **data}
        return {"id": "video", "role": "entrance", "regions": data}
    config = json.loads(Path(CAMERAS_CONFIG_PATH).read_text(encoding="utf-8"))
    camera = next(item for item in config["cameras"] if item["id"] == camera_id)
    return camera


def _strip(stats: dict) -> dict:
    keep = dict(stats)
    keep["tracks"] = [
        {key: track[key] for key in ("track_id", "xyxy", "queue_state", "role", "dwell_seconds",
                                     "group_id", "prediction", "relinked_from") if key in track}
        for track in stats["tracks"]
    ]
    return keep


def run_video(
    video: str | Path,
    out_dir: str | Path,
    camera: dict,
    model_path: str | None = None,
    tracker_type: str | None = None,
    reid_model: str | None = None,
    classifier=None,
    target_fps: float | None = None,
    imgsz: int | None = None,
    device: str | None = None,
    half: bool | None = None,
    conf: float | None = None,
    max_seconds: float | None = None,
    save_video: bool = False,
    model=None,
    progress: bool = True,
    roi_zoom: bool | None = None,
) -> dict:
    import torch

    video = Path(video)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or settings.DEVICE
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA indisponible: passage sur CPU (mesures de débit non représentatives).")
        device = "cpu"
    half = settings.HALF_PRECISION if half is None else half
    imgsz = imgsz or settings.IMGSZ
    target_fps = target_fps or settings.TARGET_FPS
    conf = settings.CONF if conf is None else conf
    model_path = model_path or settings.MODEL_PATH
    if model is None:
        from services.detectors import load_detector
        model = load_detector(model_path, device=device, half=half)

    roi_zoom = settings.ENTRANCE_ROI_ZOOM if roi_zoom is None else roi_zoom
    from services.roi_detection import merged_result, queue_crop

    roi_added = []
    processor = EntranceProcessor(camera, frame_rate=target_fps, classifier=classifier)
    marker = camera.get("staff_marker", {})
    processor.role_tracker = PersonRoleTracker(
        frame_rate=target_fps,
        hsv_lower=marker.get("hsv_lower", settings.parse_hsv(settings.STAFF_MARKER_HSV_LOWER)),
        hsv_upper=marker.get("hsv_upper", settings.parse_hsv(settings.STAFF_MARKER_HSV_UPPER)),
        minimum_ratio=marker.get("minimum_ratio", settings.STAFF_MARKER_MIN_RATIO),
        tracker_type=tracker_type,
        reid_model=reid_model,
    )

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo: {video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 25.0
    writer = None
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    predict_kwargs = dict(conf=conf, iou=settings.IOU, imgsz=imgsz, device=device,
                          classes=[0], verbose=False)
    is_yolo = getattr(model, "kind", "yolo") == "yolo"
    if is_yolo and half and device.startswith("cuda") and not str(model_path).endswith(".engine"):
        predict_kwargs["quantize"] = 16
    inference_ms, total_ms = [], []
    frame_index = analysed = 0
    next_time = 0.0
    started = time.perf_counter()
    last_stats = None
    completed = []
    with (out_dir / "tracks.jsonl").open("w", encoding="utf-8") as handle:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            video_time = frame_index / source_fps
            frame_index += 1
            if max_seconds and video_time > max_seconds:
                break
            if video_time + 1e-9 < next_time:
                continue
            next_time += 1.0 / target_fps
            tick = time.perf_counter()
            try:
                result = model.predict(frame, **predict_kwargs)[0]
            except TypeError:
                predict_kwargs.pop("quantize", None)
                predict_kwargs["half"] = bool(half and device.startswith("cuda"))
                result = model.predict(frame, **predict_kwargs)[0]
            if roi_zoom:
                box = queue_crop(camera.get("regions", {}), frame.shape[1], frame.shape[0])
                if box is not None:
                    crop_result = model.predict(frame[box[1]:box[3], box[0]:box[2]], **predict_kwargs)[0]
                    result = merged_result(result, crop_result, box, frame.shape[:2])
                    roi_added.append(result.roi_added)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            inferred = time.perf_counter()
            annotated, stats = processor.process_result(frame, result, video_time)
            done = time.perf_counter()
            inference_ms.append((inferred - tick) * 1000)
            total_ms.append((done - tick) * 1000)
            completed.extend(stats["completed_groups"])
            handle.write(json.dumps({"t": round(video_time, 3), "frame_index": frame_index - 1,
                                     "stats": _strip(stats)}) + "\n")
            last_stats = stats
            analysed += 1
            if save_video:
                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), target_fps, (width, height))
                writer.write(annotated)
            if progress and analysed % 100 == 0:
                print(f"  {video.name}: {video_time:6.1f}s  {1000 / np.mean(total_ms[-100:]):5.1f} FPS  "
                      f"file={stats['confirmed_queue_count']} entrées={stats['entries']}")
    capture.release()
    if writer is not None:
        writer.release()
    wall = time.perf_counter() - started
    completed.extend(processor.finish(next_time))
    summary = {
        "video": str(video),
        "model": str(model_path),
        "tracker": tracker_type or settings.TRACKER_TYPE,
        "reid_model": reid_model if reid_model is not None else settings.TRACKER_REID_MODEL,
        "classifier": processor.classifier.name if processor.classifier is not None else "rule",
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "imgsz": imgsz,
        "half": bool(half),
        "target_fps": target_fps,
        "source_fps": round(source_fps, 3),
        "frames_analysed": analysed,
        "wall_seconds": round(wall, 2),
        "processing_fps": round(analysed / max(wall, 1e-9), 2),
        "inference_ms_p50": round(float(np.percentile(inference_ms, 50)), 2) if inference_ms else None,
        "inference_ms_p95": round(float(np.percentile(inference_ms, 95)), 2) if inference_ms else None,
        "total_ms_p50": round(float(np.percentile(total_ms, 50)), 2) if total_ms else None,
        "total_ms_p95": round(float(np.percentile(total_ms, 95)), 2) if total_ms else None,
        "vram_peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1) if device.startswith("cuda") else None,
        "entries": last_stats["entries"] if last_stats else 0,
        "exits": last_stats["exits"] if last_stats else 0,
        "staff_crossings": last_stats["staff_crossings"] if last_stats else 0,
        "relinked_tracks": last_stats["relinked_tracks"] if last_stats else 0,
        "camera_gaps": last_stats["camera_gaps"] if last_stats else 0,
        "completed_groups": completed,
        "roi_zoom": bool(roi_zoom),
        "roi_people_added_per_frame": round(float(np.mean(roi_added)), 3) if roi_added else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
