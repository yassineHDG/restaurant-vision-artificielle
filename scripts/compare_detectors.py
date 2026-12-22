"""YOLO (pre-trained) vs Faster R-CNN (trained by us): same tests, side by side.

1. Detection on the 7 CAVIAR TEST clips (never seen in training): AP50 and
   recall at the live confidence, one frame in 5.
2. Full entrance pipeline on the same clips (ByteTrack + queue rules):
   MOTA, IDF1, ID switches, recall (scripts/caviar_benchmark.py).
3. Speed on the GPU: ms per frame for a two-camera batch at 1280x720.

Writes data/benchmarks/detectors-latest.json (shown on the website) and
RESULTATS_FASTER_RCNN.md at the project root.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RAW = ROOT / "data" / "datasets" / "caviar" / "raw"


def _predict(model, frames, conf):
    from config import settings

    kwargs = dict(conf=conf, iou=settings.IOU, imgsz=settings.IMGSZ, device=settings.DEVICE,
                  classes=[0], verbose=False)
    if getattr(model, "kind", "yolo") == "yolo" and settings.HALF_PRECISION:
        kwargs["quantize"] = 16  # same call as the live runtime
    return model.predict(frames, **kwargs)


def detection_scores(model, clips, conf_live, stride=5) -> dict:
    import cv2

    from evaluation.detection_metrics import box_iou, evaluate_detections
    from public_datasets.caviar import CLIPS, parse_ground_truth

    ground_truth, predictions = {}, {}
    hits = total = 0
    for clip in clips:
        truth = parse_ground_truth(RAW / CLIPS[clip])
        capture = cv2.VideoCapture(str(RAW / f"{clip}.mpg"))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % stride == 0 and index in truth:
                key = f"{clip}:{index}"
                result = _predict(model, frame, 0.05)[0]
                boxes = result.boxes.xyxy.cpu().numpy() if len(result.boxes) else np.zeros((0, 4))
                scores = result.boxes.conf.cpu().numpy() if len(result.boxes) else np.zeros(0)
                gt = np.asarray([obj["xyxy"] for obj in truth[index]]).reshape(-1, 4)
                ground_truth[key] = [(0, box.tolist()) for box in gt]
                predictions[key] = [(0, float(s), b.tolist()) for b, s in zip(boxes, scores)]
                live = boxes[scores >= conf_live]
                total += len(gt)
                if len(gt) and len(live):
                    hits += int((box_iou(gt, live).max(axis=1) >= 0.5).sum())
            index += 1
        capture.release()
    person = evaluate_detections(ground_truth, predictions, {0: "person"})["per_class"]["person"]
    return {"frames": len(ground_truth), "people": total, "ap50": person["ap50"],
            "ap50_95": person["ap50_95"], "recall_live": round(hits / total, 4) if total else None}


def speed(model, conf, runs=40) -> dict:
    import torch

    frames = [np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(2)]
    for _ in range(5):
        _predict(model, frames, conf)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for _ in range(runs):
        _predict(model, frames, conf)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    per_batch = (time.perf_counter() - started) / runs
    vram = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    return {"ms_per_frame": round(per_batch * 500, 2), "max_fps": round(2 / per_batch, 1),
            "two_cameras_at_10fps": bool(2 / per_batch >= 20 * 1.1),
            "peak_vram_mb": round(vram) if vram else None}


def main(argv=None) -> int:
    import torch

    import caviar_benchmark
    from config import settings
    from public_datasets.caviar import CLIPS, TEST_CLIPS
    from services.detectors import DETECTOR_LABELS, live_confidence, load_detector, usable_yolo_path

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--yolo", default=settings.MODEL_PATH)
    parser.add_argument("--frcnn", default=settings.FRCNN_MODEL_PATH)
    parser.add_argument("--skip-tracking", action="store_true")
    args = parser.parse_args(argv)

    clips = [c for c in CLIPS if c in TEST_CLIPS and (RAW / f"{c}.mpg").exists() and (RAW / CLIPS[c]).exists()]
    if not clips:
        print("Clips CAVIAR absents: lancez scripts/download_caviar.py --accept-license")
        return 2
    frcnn_path = Path(args.frcnn) if Path(args.frcnn).is_absolute() else ROOT / args.frcnn
    if not frcnn_path.exists():
        print(f"{frcnn_path} absent: entraînez d'abord (scripts/train_frcnn.py)")
        return 2

    report = {"created_at": datetime.now().isoformat(timespec="seconds"), "clips": clips,
              "conf": settings.CONF, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "detectors": {}}
    for name, path in (("yolo", usable_yolo_path(args.yolo)), ("frcnn", str(frcnn_path))):
        print(f"=== {DETECTOR_LABELS[name]} ({path})")
        model = load_detector(path, device=settings.DEVICE, half=settings.HALF_PRECISION)
        conf = live_confidence(model, settings.CONF)
        entry = {"label": DETECTOR_LABELS[name], "path": str(path), "conf": conf}
        print("  détection CAVIAR test...")
        entry["detection"] = detection_scores(model, clips, conf)
        print("   ", entry["detection"])
        print("  vitesse...")
        entry["speed"] = speed(model, conf)
        print("   ", entry["speed"])
        if name == "frcnn":
            entry["training"] = getattr(model, "metrics", {})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not args.skip_tracking:
            print("  pipeline entrée complet (ByteTrack + règles)...")
            out = ROOT / "runs" / "detectors" / f"{name}.json"
            caviar_benchmark.main(["--configs", "bytetrack", "--model", str(path), "--tag", name, "--conf", str(conf),
                                   "--out", str(ROOT / "runs" / "caviar_detectors"), "--json-out", str(out)])
            summary = json.loads(out.read_text(encoding="utf-8"))["summary"][0]
            entry["tracking"] = {k: summary.get(k) for k in
                                 ("mota", "idf1", "num_switches", "precision", "recall", "processing_fps")}
        report["detectors"][name] = entry

    bench = ROOT / "data" / "benchmarks"
    bench.mkdir(parents=True, exist_ok=True)
    (bench / "detectors-latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (bench / f"detectors-{datetime.now():%Y%m%d-%H%M%S}.json").write_text(json.dumps(report, indent=2),
                                                                          encoding="utf-8")
    (ROOT / "RESULTATS_FASTER_RCNN.md").write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    return 0


def render_markdown(report: dict) -> str:
    rows = [
        ("AP50 détection (CAVIAR test)", ("detection", "ap50")),
        ("AP50-95 détection", ("detection", "ap50_95")),
        ("Seuil de confiance utilisé sur le site", ("conf",)),
        ("Rappel à ce seuil", ("detection", "recall_live")),
        ("MOTA (suivi entrée)", ("tracking", "mota")),
        ("IDF1", ("tracking", "idf1")),
        ("Changements d'ID", ("tracking", "num_switches")),
        ("ms / image (lot de 2, 1280x720)", ("speed", "ms_per_frame")),
        ("FPS max", ("speed", "max_fps")),
        ("Tient 2 caméras à 10 FPS", ("speed", "two_cameras_at_10fps")),
        ("VRAM max (Mo)", ("speed", "peak_vram_mb")),
    ]
    dets = report["detectors"]
    lines = [f"# YOLO vs Faster R-CNN ({report['created_at']}, {report['gpu']})", "",
             "Mêmes clips de test CAVIAR (jamais vus à l'entraînement), même tracker, mêmes règles.", "",
             "| Mesure | " + " | ".join(d["label"] for d in dets.values()) + " |",
             "|---|" + "---|" * len(dets)]
    for label, keys in rows:
        values = [dets[name].get(keys[0], "—") if len(keys) == 1
                  else dets[name].get(keys[0], {}).get(keys[1], "—") for name in dets]
        values = ["oui" if v is True else "non" if v is False else str(v) for v in values]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    training = dets.get("frcnn", {}).get("training", {})
    if training:
        lines += ["", f"Faster R-CNN — validation CrowdHuman: AP50 {training.get('ap50')}, "
                      f"rappel {training.get('recall_at_0.25')} (époque {training.get('epoch')})."]
    lines += ["", "YOLO26n-pose est livré déjà entraîné sur COCO. Faster R-CNN a été entraîné par le projet: "
                  "tête de détection initialisée à vide, seul le backbone ResNet-50 part des poids ImageNet "
                  "(classification). Données: CrowdHuman + clips CAVIAR d'entraînement.",
              "", "À noter: Faster R-CNN a vu d'autres clips de la même caméra CAVIAR (jamais les 7 clips de test). "
                  "C'est l'intérêt d'entraîner son propre modèle sur des images proches de sa caméra, "
                  "mais cela lui donne un avantage sur ce test par rapport à YOLO.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
