"""Inference speed: PyTorch FP32 vs FP16 vs TensorRT FP16 (and INT8), batch 1 and 2.

Exports the pose model to a TensorRT engine (dynamic batch up to 2, the two-camera
batch), then times every backend on real frames from a video and checks that the
detections stay equivalent to FP32 (person count and box recall at IoU 0.5).

    uv run python scripts/benchmark_inference.py --video videos/raw/dublin-03h00-03h10.mp4
    uv run python scripts/benchmark_inference.py --video ... --int8      # adds INT8 (calibration on coco8-pose)

To use an engine in the app: MODEL_PATH=models/yolo26n-pose-<imgsz>-fp16.engine and IMGSZ=<imgsz> in .env.
TensorRT must be installed in the venv: ``uv pip install tensorrt`` (CUDA 13 wheels).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluation.detection_metrics import box_iou  # noqa: E402


def read_frames(video: str | None, count: int, size=(1280, 720)) -> list[np.ndarray]:
    frames = []
    if video:
        capture = cv2.VideoCapture(video)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or count
        step = max(1, total // count)
        index = 0
        while len(frames) < count:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
            index += step
        capture.release()
    if not frames:
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8) for _ in range(count)]
    return frames


def export_engine(model_path: str, imgsz: int, int8: bool) -> str:
    """Export a TensorRT engine and give it its own name (one file per size / precision).

    Ultralytics always writes ``<stem>.engine``; without renaming, the INT8 export would
    overwrite the FP16 one and both benchmark rows would time the same file.
    """
    from ultralytics import YOLO

    model = YOLO(model_path)
    common = dict(format="engine", imgsz=imgsz, dynamic=True, batch=2, workspace=4, device=0)
    extra = {"data": "coco8-pose.yaml"} if int8 else {}
    try:
        exported = model.export(**common, quantize=8 if int8 else 16, **extra)
    except Exception as exc:  # older Ultralytics: half/int8 instead of quantize
        print(f"export with quantize failed ({exc}); retrying with half/int8")
        exported = model.export(**common, half=not int8, int8=int8, **extra)
    exported = Path(exported)
    target = exported.with_name(f"{Path(model_path).stem}-{imgsz}-{'int8' if int8 else 'fp16'}.engine")
    exported.replace(target)
    print(f"Moteur TensorRT: {target}")
    return str(target)


def time_backend(name, model, frames, batch, imgsz, extra, repeats):
    import torch

    batches = [frames[i:i + batch] for i in range(0, len(frames) - batch + 1, batch)]
    for warm in batches[:5]:
        model.predict(warm, imgsz=imgsz, device=0, classes=[0], verbose=False, **extra)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings, outputs = [], []
    for _ in range(repeats):
        for chunk in batches:
            start = time.perf_counter()
            results = model.predict(chunk, imgsz=imgsz, device=0, classes=[0], verbose=False, **extra)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000 / len(chunk))
            if len(outputs) < len(frames):
                outputs.extend(r.boxes.xyxy.cpu().numpy() for r in results)
    return {
        "backend": name,
        "batch": batch,
        "ms_per_frame_p50": round(float(np.percentile(timings, 50)), 2),
        "ms_per_frame_p95": round(float(np.percentile(timings, 95)), 2),
        "fps": round(1000 / float(np.mean(timings)), 1),
        "vram_peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }, outputs[: len(frames)]


def agreement(reference, candidate) -> dict:
    count_diff, recalls = [], []
    for ref, cand in zip(reference, candidate):
        count_diff.append(abs(len(ref) - len(cand)))
        if len(ref):
            iou = box_iou(ref, cand)
            recalls.append(float((iou.max(axis=1) >= 0.5).mean()) if iou.size else 0.0)
    return {"mean_abs_count_diff": round(float(np.mean(count_diff)), 3),
            "box_recall_vs_fp32": round(float(np.mean(recalls)), 4) if recalls else None}


def main(argv=None) -> int:
    import torch
    from ultralytics import YOLO

    from config import settings

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=settings.MODEL_PATH)
    parser.add_argument("--video", default=None)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=settings.IMGSZ)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--skip-trt", action="store_true")
    parser.add_argument("--engine", default="", help="use an existing engine instead of exporting")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print("Ce benchmark exige CUDA.")
        return 2

    frames = read_frames(args.video, args.frames)
    backends = [("pytorch_fp32", args.model, {}), ("pytorch_fp16", args.model, {"quantize": 16})]
    if not args.skip_trt:
        engine = args.engine or export_engine(args.model, args.imgsz, int8=False)
        backends.append(("tensorrt_fp16", engine, {}))
        if args.int8:
            int8_engine = export_engine(args.model, args.imgsz, int8=True)
            backends.append(("tensorrt_int8", int8_engine, {}))

    rows, reference = [], None
    for name, path, extra in backends:
        model = YOLO(path, task="pose")
        for batch in (1, 2):
            try:
                row, outputs = time_backend(name, model, frames, batch, args.imgsz, extra, args.repeats)
            except TypeError:
                extra = {"half": True} if extra.get("quantize") else extra
                row, outputs = time_backend(name, model, frames, batch, args.imgsz, extra, args.repeats)
            if reference is None:
                reference = outputs
            row.update(agreement(reference, outputs))
            rows.append(row)
            print(json.dumps(row))

    payload = {"created_at": datetime.now().isoformat(timespec="seconds"),
               "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "model": args.model, "imgsz": args.imgsz, "frames": len(frames), "results": rows}
    bench = ROOT / "data" / "benchmarks"
    bench.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (bench / f"inference-{stamp}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    columns = list(rows[0])
    table = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    table += ["| " + " | ".join(str(row.get(c)) for c in columns) + " |" for row in rows]
    (bench / f"inference-{stamp}.md").write_text(
        f"# Inférence — {payload['gpu']}, {args.imgsz}px\n\n" + "\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
