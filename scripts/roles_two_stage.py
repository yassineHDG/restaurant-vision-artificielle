"""Staff / customer roles: one-stage detector vs two-stage (person detector + crop classifier).

Why: the first YOLO26n role detector scored mAP50 = 8.97 % on the held-out room with only
368 training images. Finding people is already solved by the COCO-pretrained pose model;
what is hard is the *role*. The two-stage pipeline keeps the COCO person boxes and learns
only ``customer_seated / customer_standing / staff`` on person crops, which needs far
less data. Both pipelines are scored with the same metric code (evaluation/detection_metrics).

Commands (PowerShell, dataset path from config/restaurant_roles.yaml)::

    uv run python scripts/roles_two_stage.py prepare
    uv run python scripts/roles_two_stage.py train --model yolo26n-cls.pt --epochs 60 --batch 64
    uv run python scripts/roles_two_stage.py evaluate `
        --classifier runs/roles_cls/roles-cls-yolo26n/weights/best.pt `
        --compare runs/roles/interior-v2-20261104/roles-yolo26n-seed42-2/weights/best.pt `
        --save-errors

``evaluate`` writes data/benchmarks/roles-comparison-*.{json,md} and, with
``--save-errors``, crops of every miss / false alarm / wrong role under
runs/roles_errors/<pipeline>/ to review annotations before the next run.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluation.detection_metrics import box_iou, evaluate_detections, read_yolo_labels  # noqa: E402

DEFAULT_DATA = ROOT / "config" / "restaurant_roles.yaml"
CROPS = ROOT / "data" / "training" / "roles_crops"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset(path: Path) -> tuple[Path, dict[int, str]]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    root = Path(config["path"])
    if not root.is_absolute():
        root = (Path(path).parent / root).resolve()
    names = config["names"]
    names = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    return root, names


def split_images(root: Path, split: str) -> list[Path]:
    folder = root / "images" / split
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def label_path(root: Path, image: Path, split: str) -> Path:
    relative = image.relative_to(root / "images" / split)
    return (root / "labels" / split / relative).with_suffix(".txt")


def crop(image: np.ndarray, box, pad: float = 0.1) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
    x2, y2 = int(min(width, x2 + pw)), int(min(height, y2 + ph))
    return image[y1:y2, x1:x2]


# ---------------------------------------------------------------------- prepare
def cmd_prepare(args) -> int:
    root, names = load_dataset(Path(args.data))
    out = Path(args.out)
    counts = {}
    for split in ("train", "val", "test"):
        counts[split] = {name: 0 for name in names.values()}
        for image_path in split_images(root, split):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            height, width = image.shape[:2]
            for index, (cls, box) in enumerate(read_yolo_labels(label_path(root, image_path, split), width, height)):
                patch = crop(image, box, args.pad)
                if patch.size == 0 or min(patch.shape[:2]) < 8:
                    continue
                target = out / split / names[cls] / f"{image_path.stem}_{index}.jpg"
                target.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(target), patch)
                counts[split][names[cls]] += 1
    print(json.dumps(counts, indent=2))
    (out / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(f"Découpes écrites dans {out}")
    return 0


# ---------------------------------------------------------------------- train
def cmd_train(args) -> int:
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(Path(args.crops).resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, seed=args.seed, patience=args.patience,
        project=str(Path(args.project).resolve()), name=f"roles-cls-{Path(args.model).stem}",
        exist_ok=False, plots=True, verbose=True,
    )
    print("Meilleurs poids:", model.trainer.best)
    return 0


# ---------------------------------------------------------------------- evaluate
def _two_stage_predictions(images, detector, classifier, names, args):
    name_to_id = {name: cls for cls, name in names.items()}
    predictions = {}
    for image_path in images:
        image = cv2.imread(str(image_path))
        result = detector.predict(image, conf=args.person_conf, iou=0.6, imgsz=args.imgsz,
                                  device=args.device, classes=[0], verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.empty((0, 4))
        scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.empty((0,))
        crops = [crop(image, box) for box in boxes]
        valid = [index for index, patch in enumerate(crops) if patch.size and min(patch.shape[:2]) >= 8]
        items = []
        if valid:
            outputs = classifier.predict([crops[i] for i in valid], imgsz=args.cls_imgsz,
                                         device=args.device, verbose=False)
            for index, output in zip(valid, outputs):
                probabilities = output.probs.data.cpu().numpy()
                cls_names = output.names
                # one box per class (score = person conf x class prob) keeps AP well defined
                for cls_index, probability in enumerate(probabilities):
                    role = cls_names[cls_index]
                    if role in name_to_id and probability >= 0.05:
                        items.append((name_to_id[role], float(scores[index] * probability),
                                      boxes[index].tolist()))
        predictions[str(image_path)] = items
    return predictions


def _one_stage_predictions(images, model, args):
    predictions = {}
    for image_path in images:
        result = model.predict(str(image_path), conf=0.001, iou=0.6, imgsz=args.imgsz,
                               device=args.device, verbose=False, max_det=300)[0]
        items = []
        if result.boxes is not None:
            for box, cls, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(),
                                       result.boxes.conf.cpu().numpy()):
                items.append((int(cls), float(score), box.tolist()))
        predictions[str(image_path)] = items
    return predictions


def _save_errors(name, ground_truth, predictions, names, out_root: Path, score_threshold=0.25):
    out = out_root / name
    counts = {"missed": 0, "false_alarm": 0, "wrong_role": 0}
    for image_path, gts in ground_truth.items():
        image = cv2.imread(image_path)
        preds = [p for p in predictions.get(image_path, []) if p[1] >= score_threshold]
        # keep the best class per box for error review
        gt_boxes = np.asarray([box for _, box in gts]).reshape(-1, 4)
        pred_boxes = np.asarray([box for _, _, box in preds]).reshape(-1, 4)
        ious = box_iou(gt_boxes, pred_boxes)
        stem = Path(image_path).stem
        for i, (cls, box) in enumerate(gts):
            matches = np.where(ious[i] >= 0.5)[0] if len(preds) else []
            if len(matches) == 0:
                kind, label = "missed", names[cls]
            else:
                best = max(matches, key=lambda j: preds[j][1])
                if preds[best][0] == cls:
                    continue
                kind, label = "wrong_role", f"{names[cls]}_as_{names[preds[best][0]]}"
            counts[kind] += 1
            target = out / kind / f"{label}__{stem}_{i}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), crop(image, box, 0.25))
        for j, (cls, score, box) in enumerate(preds):
            if len(gts) and (ious[:, j] >= 0.5).any():
                continue
            counts["false_alarm"] += 1
            target = out / "false_alarm" / f"{names[cls]}_{score:.2f}__{stem}_{j}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), crop(image, box, 0.25))
    return counts


def cmd_evaluate(args) -> int:
    from ultralytics import YOLO

    root, names = load_dataset(Path(args.data))
    images = split_images(root, args.split)
    if not images:
        print(f"Aucune image dans {root / 'images' / args.split}")
        return 2
    ground_truth = {}
    for image_path in images:
        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]
        ground_truth[str(image_path)] = read_yolo_labels(label_path(root, image_path, args.split), width, height)

    pipelines = {}
    if args.classifier:
        detector = YOLO(args.detector)
        classifier = YOLO(args.classifier)
        pipelines["two_stage"] = _two_stage_predictions(images, detector, classifier, names, args)
    for weights in [item.strip() for item in args.compare.split(",") if item.strip()]:
        pipelines[f"one_stage:{Path(weights).parent.parent.name}"] = _one_stage_predictions(images, YOLO(weights), args)
    if not pipelines:
        print("Donnez --classifier et/ou --compare")
        return 2

    report = {"created_at": datetime.now().isoformat(timespec="seconds"), "split": args.split,
              "images": len(images), "dataset": str(root), "pipelines": {}}
    rows = []
    for name, predictions in pipelines.items():
        metrics = evaluate_detections(ground_truth, predictions, names)
        if args.save_errors:
            metrics["errors"] = _save_errors(name.replace(":", "_"), ground_truth, predictions, names,
                                             ROOT / "runs" / "roles_errors")
        report["pipelines"][name] = metrics
        row = {"pipeline": name, "mAP50": metrics["map50"], "mAP50-95": metrics["map50_95"]}
        row.update({f"AP50 {cls}": value["ap50"] for cls, value in metrics["per_class"].items()})
        rows.append(row)
        print(name, json.dumps(row))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bench = ROOT / "data" / "benchmarks"
    bench.mkdir(parents=True, exist_ok=True)
    (bench / f"roles-comparison-{stamp}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    columns = list(rows[0])
    table = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    table += ["| " + " | ".join(str(row[c]) for c in columns) + " |" for row in rows]
    (bench / f"roles-comparison-{stamp}.md").write_text(
        f"# Rôles — split {args.split} ({len(images)} images)\n\n" + "\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--data", default=str(DEFAULT_DATA))
    prepare.add_argument("--out", default=str(CROPS))
    prepare.add_argument("--pad", type=float, default=0.1)
    train = commands.add_parser("train")
    train.add_argument("--crops", default=str(CROPS))
    train.add_argument("--model", default="yolo26n-cls.pt")
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--imgsz", type=int, default=224)
    train.add_argument("--batch", type=int, default=64)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--patience", type=int, default=20)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--project", default=str(ROOT / "runs" / "roles_cls"))
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--data", default=str(DEFAULT_DATA))
    evaluate.add_argument("--split", default="test")
    evaluate.add_argument("--detector", default="models/yolo26n-pose.pt")
    evaluate.add_argument("--classifier", default="")
    evaluate.add_argument("--compare", default="", help="one-stage role detector weights, comma-separated")
    evaluate.add_argument("--imgsz", type=int, default=640)
    evaluate.add_argument("--cls-imgsz", type=int, default=224)
    evaluate.add_argument("--person-conf", type=float, default=0.15)
    evaluate.add_argument("--device", default="cuda:0")
    evaluate.add_argument("--save-errors", action="store_true")
    args = parser.parse_args(argv)
    return {"prepare": cmd_prepare, "train": cmd_train, "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
