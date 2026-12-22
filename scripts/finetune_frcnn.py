"""Fine-tune our Faster R-CNN on empty scenes, then measure its live threshold.

Starts from models/frcnn_person.pt (the model we trained) and mixes, at each epoch:
  * a random part of the original data (CrowdHuman + CAVIAR train), so it keeps finding people;
  * the terrace without anyone, the terrace with pasted people, CrowdHuman backgrounds
    (scripts/prepare_empty_scenes.py).

Epoch and threshold are chosen on the validation parts only. The test recordings are
used once, at the end, for the before / after table. The new model replaces the old one
only when it invents fewer people AND still finds them; otherwise nothing changes.

Outputs: models/frcnn_person_v2.pt, models/frcnn_person_v1.pt (backup of the first model),
         data/benchmarks/frcnn-finetune.json, RESULTATS_SCENES_VIDES.md

    python scripts/finetune_frcnn.py            (RTX 3090: about 30-45 min)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_frcnn import BEST, DATA, TRAIN_SIZES, PersonDataset, collate, read_jsonl  # noqa: E402

EMPTY = ROOT / "data" / "datasets" / "empty_scenes"
V1 = ROOT / "models" / "frcnn_person_v1.pt"
V2 = ROOT / "models" / "frcnn_person_v2.pt"
OLD_CONF = 0.25
THRESHOLDS = [round(0.25 + 0.05 * i, 2) for i in range(12)]  # 0.25 .. 0.80


def detect(model, records, device, batch_size=8, workers=2) -> list[tuple]:
    """[(ground truth boxes, predicted boxes, scores)] at confidence >= 0.05."""
    import torch

    loader = torch.utils.data.DataLoader(PersonDataset(records, train=False), batch_size=batch_size,
                                         shuffle=False, num_workers=workers, collate_fn=collate)
    model.eval()
    model.roi_heads.score_thresh = 0.05
    rows = []
    with torch.inference_mode():
        for images, targets in loader:
            images = [image.to(device).float().div_(255) for image in images]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                outputs = model(images)
            for target, output in zip(targets, outputs):
                rows.append((target["boxes"].numpy(), output["boxes"].float().cpu().numpy(),
                             output["scores"].float().cpu().numpy()))
    return rows


def ap50(rows) -> float:
    from evaluation.detection_metrics import evaluate_detections

    truth = {str(i): [(0, b.tolist()) for b in gt] for i, (gt, _, _) in enumerate(rows)}
    found = {str(i): [(0, float(s), b.tolist()) for b, s in zip(boxes, scores)]
             for i, (_, boxes, scores) in enumerate(rows)}
    return float(evaluate_detections(truth, found, {0: "person"})["per_class"]["person"]["ap50"] or 0.0)


def recall(rows, conf: float) -> float | None:
    from evaluation.detection_metrics import box_iou

    hits = total = 0
    for gt, boxes, scores in rows:
        kept = boxes[scores >= conf]
        total += len(gt)
        if len(gt) and len(kept):
            hits += int((box_iou(gt, kept).max(axis=1) >= 0.5).sum())
    return round(hits / total, 4) if total else None


def invented(rows, conf: float) -> float:
    """People invented per image: detections that touch no labelled person (IoU < 0.3)."""
    from evaluation.detection_metrics import box_iou

    count = 0
    for gt, boxes, scores in rows:
        kept = boxes[scores >= conf]
        if len(kept):
            count += len(kept) if not len(gt) else int((box_iou(gt, kept).max(axis=0) < 0.3).sum())
    return round(count / max(1, len(rows)), 4)


def by_source(records, source):
    return [r for r in records if r["source"] == source]


def choose_threshold(empty_rows, people_rows, limit: float = 0.02, max_loss: float = 0.05) -> float:
    """Lowest threshold with at most ``limit`` invented person per image, unless it costs
    more than ``max_loss`` recall compared with the first threshold."""
    reference = recall(people_rows, THRESHOLDS[0]) or 0.0
    best = THRESHOLDS[0]
    for conf in THRESHOLDS:
        if (recall(people_rows, conf) or 0.0) < reference - max_loss:
            break
        best = conf
        if invented(empty_rows, conf) <= limit:
            break
    return best


def accept(before: dict, after: dict) -> tuple[bool, str]:
    """Replace the model only if it is clearly better on empty scenes and not worse elsewhere."""
    if after["invented"] > 0.5 * before["invented"]:
        return False, "les personnes inventées n'ont pas été divisées par deux"
    if after["terrace_recall"] is not None and before["terrace_recall"] is not None \
            and after["terrace_recall"] < before["terrace_recall"] - 0.05:
        return False, "il retrouve moins bien les personnes sur la terrasse"
    if after["caviar_ap50"] is not None and before["caviar_ap50"] is not None \
            and after["caviar_ap50"] < before["caviar_ap50"] - 0.03:
        return False, "il est moins bon sur la caméra d'entrée (CAVIAR)"
    return True, "moins de personnes inventées, sans perte ailleurs"


def test_scores(path, conf, records, device) -> dict:
    from compare_detectors import RAW, detection_scores
    from public_datasets.caviar import CLIPS, TEST_CLIPS
    from services.detectors import FasterRCNNDetector

    detector = FasterRCNNDetector(path, device=str(device))
    empty = detect(detector.model, by_source(records, "terrace_empty"), device)
    people = detect(detector.model, by_source(records, "terrace_people"), device)
    night = [r for r in by_source(records, "terrace_empty") if "nuit" in r["image"]]
    day = [r for r in by_source(records, "terrace_empty") if "nuit" not in r["image"]]
    clips = [c for c in CLIPS if c in TEST_CLIPS and (RAW / f"{c}.mpg").exists() and (RAW / CLIPS[c]).exists()]
    caviar = detection_scores(detector, clips, conf) if clips else {}
    return {"conf": conf, "images": len(empty), "invented": invented(empty, conf),
            "invented_night": invented(detect(detector.model, night, device), conf) if night else None,
            "invented_day": invented(detect(detector.model, day, device), conf) if day else None,
            "terrace_recall": recall(people, conf),
            "caviar_ap50": caviar.get("ap50"), "caviar_recall": caviar.get("recall_live")}


def markdown(report: dict) -> str:
    before, after = report["test"]["before"], report["test"]["after"]
    rows = [("Seuil de confiance", "conf"), ("Personnes inventées par image (terrasse vide, test)", "invented"),
            ("&nbsp;&nbsp;dont nuit", "invented_night"), ("&nbsp;&nbsp;dont jour", "invented_day"),
            ("Personnes retrouvées sur la terrasse (collées dans l'image)", "terrace_recall"),
            ("AP50 caméra d'entrée (CAVIAR test)", "caviar_ap50"), ("Rappel CAVIAR test", "caviar_recall")]
    lines = [f"# Faster R-CNN réentraîné avec des scènes vides ({report['created_at']})", "",
             "| Mesure | Avant | Après |", "|---|---|---|"]
    lines += [f"| {label} | {before[key]} | {after[key]} |" for label, key in rows]
    verdict = "remplace l'ancien" if report["installed"] else "n'est PAS installé, l'ancien reste en place"
    lines += ["", f"**Le nouveau modèle {verdict}** : {report['reason']}.", "",
              f"Images de test vides : {before['images']}, issues d'enregistrements non utilisés à l'entraînement, "
              "mais de la même caméra et proches dans le temps : ces chiffres ne valent pas pour une autre caméra.",
              "Les personnes « retrouvées sur la terrasse » sont des silhouettes collées par ordinateur, "
              "pas de vrais clients : à confirmer avec une vidéo où il y a du monde.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    import torch

    from services.detectors import build_frcnn, save_frcnn_checkpoint

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--people-images", type=int, default=7500, help="original images per epoch")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-iters", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=500)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    random.seed(0)
    torch.manual_seed(0)

    if not (EMPTY / "train.jsonl").exists() or not (DATA / "train.jsonl").exists():
        print("Données absentes: lancez d'abord PREPARER_SCENES_VIDES.bat")
        return 2
    source = V1 if V1.exists() else BEST  # always restart from the first model
    if not source.exists():
        print(f"{source} absent: lancez d'abord ENTRAINER_FASTER_RCNN.bat")
        return 2
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    torch.backends.cudnn.benchmark = False
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    min_size, max_size = int(checkpoint["min_size"]), int(checkpoint["max_size"])
    model = build_frcnn(min_size, max_size, pretrained_backbone=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    train_sizes = tuple(s for s in TRAIN_SIZES if s != min_size) + (min_size,)

    base = read_jsonl(DATA / "train.jsonl")
    empty_train = read_jsonl(EMPTY / "train.jsonl")
    val = read_jsonl(EMPTY / "val.jsonl")
    test = read_jsonl(EMPTY / "test.jsonl")
    crowd_val = read_jsonl(DATA / "val.jsonl", args.val_limit)
    empty_val, people_val = by_source(val, "terrace_empty"), by_source(val, "terrace_people")
    print(f"Départ: {source.name} | par époque: {min(len(base), args.people_images)} images d'origine "
          f"+ {len(empty_train)} nouvelles | validation: {len(empty_val)} vides, {len(people_val)} avec personnes", flush=True)

    def validate() -> dict:
        empty_rows, people_rows = detect(model, empty_val, device), detect(model, people_val, device)
        crowd = detect(model, crowd_val, device)
        conf = choose_threshold(empty_rows, people_rows)
        return {"crowdhuman_ap50": round(ap50(crowd), 4), "conf": conf,
                "invented_at_0.25": invented(empty_rows, OLD_CONF), "invented_at_conf": invented(empty_rows, conf),
                "terrace_recall_at_conf": recall(people_rows, conf), "crowdhuman_recall_at_conf": recall(crowd, conf)}

    start = validate()
    print("Avant:", json.dumps(start), flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history, best = [], None
    step = 0
    for epoch in range(args.epochs):
        records = random.sample(base, min(len(base), args.people_images)) + empty_train
        loader = torch.utils.data.DataLoader(
            PersonDataset(records, train=True), batch_size=args.batch, shuffle=True, num_workers=args.workers,
            collate_fn=collate, pin_memory=device.type == "cuda", drop_last=True)
        iterations = min(len(loader), args.max_iters) if args.max_iters else len(loader)
        model.train()
        model.transform.min_size = train_sizes
        started = last = time.time()
        running, seen, window = 0.0, 0, 0
        decay = 0.1 if args.epochs > 1 and epoch == args.epochs - 1 else 1.0
        for iteration, (images, targets) in enumerate(loader):
            if iteration >= iterations:
                break
            for group in optimizer.param_groups:
                group["lr"] = args.lr * decay * min(1.0, (step + 1) / 300)
            images = [image.to(device, non_blocking=True).float().div_(255) for image in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = sum(model(images, targets).values())
            optimizer.zero_grad(set_to_none=True)
            if not math.isfinite(loss.item()):
                print("  perte non finie, lot ignoré")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(optimizer)
            scaler.update()
            running, seen, step, window = running + loss.item(), seen + 1, step + 1, window + len(images)
            now = time.time()
            if now - last > 30 or iteration == iterations - 1:
                rate = window / max(now - last, 1e-6)
                left = (iterations - iteration - 1) * args.batch / max(rate, 1e-6) / 60
                print(f"  époque {epoch + 1}/{args.epochs} it {iteration + 1}/{iterations} perte {running / seen:.3f} "
                      f"| {rate:.1f} img/s | fin d'époque dans {left:.0f} min", flush=True)
                last, window = now, 0
        model.transform.min_size = (min_size,)
        entry = {"epoch": epoch + 1, "loss": round(running / max(seen, 1), 4),
                 "minutes": round((time.time() - started) / 60, 1), **validate()}
        history.append(entry)
        print("  ->", json.dumps(entry), flush=True)
        # fewest invented people first, then people found; CrowdHuman must not drop by more than 0.02
        ok = entry["crowdhuman_ap50"] >= start["crowdhuman_ap50"] - 0.02
        key = (ok, -entry["invented_at_conf"], entry["terrace_recall_at_conf"] or 0.0)
        if best is None or key > best[0]:
            best = (key, entry)
            save_frcnn_checkpoint(V2, model, min_size, max_size, live_conf=entry["conf"],
                                  metrics={"ap50": entry["crowdhuman_ap50"], "epoch": f"v2-{entry['epoch']}",
                                           "recall_at_0.25": None, "finetune": entry},
                                  trained_on=checkpoint.get("trained_on", {}))
            print(f"  meilleure époque pour l'instant: {epoch + 1}", flush=True)
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Test final (enregistrements jamais utilisés)...", flush=True)
    before = test_scores(source, OLD_CONF, test, device)
    after = test_scores(V2, best[1]["conf"], test, device)
    installed, reason = accept(before, after)
    if installed:
        if not V1.exists():
            shutil.copy2(BEST, V1)
        shutil.copy2(V2, BEST)
    report = {"created_at": datetime.now().isoformat(timespec="seconds"), "start": start, "epochs": history,
              "chosen_epoch": best[1]["epoch"], "test": {"before": before, "after": after},
              "installed": installed, "reason": reason, "args": vars(args)}
    out = ROOT / "data" / "benchmarks" / "frcnn-finetune.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = markdown(report)
    (ROOT / "RESULTATS_SCENES_VIDES.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # same Windows exit crash as train_frcnn.py
