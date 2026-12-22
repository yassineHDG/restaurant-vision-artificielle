"""Two simultaneous streams through the real MultiCameraRuntime (hand-over page 6).

Plays the dining and entrance videos together with the shared GPU model and samples
the runtime status every second: analysed FPS per camera, VRAM (torch + nvidia-smi),
skipped / dropped frames, lag and its trend, reconnects, 640->512 fallback. The run
is judged against the hand-over criteria (10 FPS per camera, no OOM, no growing lag,
VRAM budget) and written to data/benchmarks/two-streams-*.{json,md}.

    uv run python scripts/benchmark_two_streams.py `
        --dining videos/raw/storefront-now-10min.mp4 `
        --entrance videos/raw/dublin-03h00-03h10.mp4 --seconds 300
    # effect of the role detector
    uv run python scripts/benchmark_two_streams.py ... --role-model runs/roles/.../best.pt
    # TensorRT engine
    uv run python scripts/benchmark_two_streams.py ... --model models/yolo26n-pose.engine

Stop the web server first (Ctrl+C) so the GPU is free.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def nvidia_smi() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()[0]
        used, utilization = [float(value) for value in output.split(",")]
        return {"memory_used_mib": used, "utilization_pct": utilization}
    except Exception:
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dining", required=True)
    parser.add_argument("--entrance", required=True)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--model", default="")
    parser.add_argument("--role-model", default="")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--vram-budget-mib", type=float, default=3600, help="RTX 3050 reference budget")
    args = parser.parse_args(argv)

    # settings are read at import time: override them before importing the runtime
    os.environ["DINING_VIDEO_PATH"] = str(Path(args.dining).resolve())
    os.environ["ENTRANCE_VIDEO_PATH"] = str(Path(args.entrance).resolve())
    if args.model:
        os.environ["MODEL_PATH"] = args.model
    os.environ["ROLE_MODEL_PATH"] = args.role_model
    if args.imgsz:
        os.environ["IMGSZ"] = str(args.imgsz)
    if args.fps:
        os.environ["TARGET_FPS"] = str(args.fps)
    if args.conf:
        os.environ["CONF"] = str(args.conf)
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    from config import settings
    from main import _prepare_database
    from multi_camera_runtime import MultiCameraRuntime

    _prepare_database()  # same schema / table sync as the web app
    runtime = MultiCameraRuntime()
    runtime.start()
    samples = []
    started = time.monotonic()
    try:
        while time.monotonic() - started < args.seconds:
            time.sleep(1.0)
            status = runtime.get_status()
            sample = {
                "elapsed": round(time.monotonic() - started, 1),
                "state": status["state"],
                "performance": status["performance"],
                "gpu": status["gpu"],
                "cameras": status["cameras"],
                "nvidia_smi": nvidia_smi(),
            }
            samples.append(sample)
            cams = " ".join(
                f"{cid}:{cam['state']} {cam['frames_analyzed']}f lag={cam['lag_seconds']}s"
                for cid, cam in status["cameras"].items()
            )
            print(f"{sample['elapsed']:6.0f}s  {status['performance']['inference_fps']:5.1f} FPS  {cams}")
            if status["state"] in {"completed", "error", "stopped"}:
                break
    finally:
        runtime.stop()
        peak_torch = torch.cuda.max_memory_reserved() / 1024**2 if torch.cuda.is_available() else None

    final = samples[-1] if samples else {}
    elapsed = final.get("elapsed", 0.0) or 1e-9
    per_camera = {}
    for camera_id, camera in final.get("cameras", {}).items():
        if not camera.get("active"):
            continue
        lags = [s["cameras"][camera_id]["lag_seconds"] for s in samples]
        times = [s["elapsed"] for s in samples]
        slope = float(np.polyfit(times[len(times) // 3:], lags[len(lags) // 3:], 1)[0]) if len(lags) > 6 else 0.0
        per_camera[camera_id] = {
            "frames_analyzed": camera["frames_analyzed"],
            # analysed frames per second of *video*: the "10 FPS per camera" criterion
            "analysed_fps": round(camera["frames_analyzed"] / max(camera["video_time_seconds"], 1e-9), 2),
            "frames_skipped": camera["frames_skipped"],
            "frames_dropped": camera["frames_dropped"],
            "max_lag_seconds": round(max(lags), 3) if lags else None,
            "lag_trend_s_per_s": round(slope, 4),
            "reconnects": camera["reconnects"],
            "final_state": camera["state"],
            "error": camera["error"],
        }
    smi = [s["nvidia_smi"]["memory_used_mib"] for s in samples if s.get("nvidia_smi")]
    target = settings.TARGET_FPS
    criteria = {
        f"fps_per_camera>={target * 0.95:.1f}": all(c["analysed_fps"] >= target * 0.95 for c in per_camera.values()),
        "no_error": final.get("state") != "error",
        "lag_not_growing": all(c["lag_trend_s_per_s"] < 0.02 for c in per_camera.values()),
        f"vram<={args.vram_budget_mib:.0f}MiB": (peak_torch or 0) <= args.vram_budget_mib,
    }
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "gpu": final.get("gpu", {}).get("name"),
        "torch": torch.__version__,
        "model": settings.MODEL_PATH,
        "role_model": settings.ROLE_MODEL_PATH or None,
        "conf": settings.CONF,
        "target_fps_per_camera": target,
        "seconds": elapsed,
        "inference_fps_total": final.get("performance", {}).get("inference_fps"),
        "input_size": final.get("performance", {}).get("input_size"),
        "resolution_adjustment": final.get("performance", {}).get("resolution_adjustment"),
        "vram_torch_peak_reserved_mib": round(peak_torch, 1) if peak_torch else None,
        "vram_nvidia_smi_peak_mib": max(smi) if smi else None,
        "per_camera": per_camera,
        "criteria": criteria,
        "passed": all(criteria.values()),
    }
    bench = ROOT / "data" / "benchmarks"
    bench.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (bench / f"two-streams-{stamp}.json").write_text(json.dumps({"summary": summary, "samples": samples}, indent=2),
                                                     encoding="utf-8")
    lines = [f"# Deux flux — {summary['gpu']}", "", f"Modèle `{summary['model']}`, rôle `{summary['role_model']}`, "
             f"{summary['seconds']:.0f} s, entrée {summary['input_size']} px, "
             f"VRAM pic {summary['vram_torch_peak_reserved_mib']} MiB (torch) / {summary['vram_nvidia_smi_peak_mib']} MiB (nvidia-smi).",
             "", "| caméra | FPS analysé | sautées | perdues | retard max | tendance retard | reconnexions | état |",
             "|---|---|---|---|---|---|---|---|"]
    for camera_id, camera in per_camera.items():
        lines.append(f"| {camera_id} | {camera['analysed_fps']} | {camera['frames_skipped']} | {camera['frames_dropped']} | "
                     f"{camera['max_lag_seconds']} | {camera['lag_trend_s_per_s']} | {camera['reconnects']} | {camera['final_state']} |")
    lines += ["", "Critères: " + ", ".join(f"{k} {'OK' if v else 'ÉCHEC'}" for k, v in criteria.items())]
    (bench / f"two-streams-{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
