"""Train the project's own person detector (Faster R-CNN ResNet-50 FPN v2).

The detection head (RPN + box head) starts empty; only the ResNet-50 backbone
starts from ImageNet classification weights. Data: data/datasets/person_frcnn
(built by scripts/prepare_person_dataset.py: CrowdHuman + CAVIAR train clips).

Resumes automatically: if the run stops (power cut, Ctrl+C), launch it again and
it continues from models/frcnn_person_last.pt.

Outputs:
  models/frcnn_person.pt         best epoch (val AP50), used by the website
  models/frcnn_person_last.pt    resume state
  data/benchmarks/frcnn-training.json  loss / AP50 per epoch

Typical: python scripts/train_frcnn.py            (RTX 3090: about 20 min per epoch, measured)
Smoke test: python scripts/train_frcnn.py --max-iters 20 --epochs 1 --device cpu --no-pretrained
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "datasets" / "person_frcnn"
BEST = ROOT / "models" / "frcnn_person.pt"
LAST = ROOT / "models" / "frcnn_person_last.pt"
HISTORY = ROOT / "data" / "benchmarks" / "frcnn-training.json"
TRAIN_SIZES = (576, 608, 672, 704, 640)  # multi-scale; eval uses the last one


def read_jsonl(path: Path, limit: int = 0) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return records[:limit] if limit else records


class PersonDataset:
    """Returns (uint8 CHW tensor, {"boxes", "labels"}); images pre-shrunk to the train size."""

    def __init__(self, records, train: bool, max_side: int = 1200, short_side: int = 704):
        self.records = records
        self.train = train
        self.max_side = max_side
        self.short_side = short_side

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import cv2
        import numpy as np
        import torch

        record = self.records[index]
        path = Path(record["image"])
        image = cv2.imread(str(path if path.is_absolute() else ROOT / path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(record["image"])
        boxes = np.asarray(record["boxes"], dtype=np.float32).reshape(-1, 4)
        height, width = image.shape[:2]
        scale = min(self.short_side / min(height, width), self.max_side / max(height, width), 1.0)
        if scale < 1.0:
            image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
            boxes *= scale
            height, width = image.shape[:2]
        if self.train:
            if random.random() < 0.5:
                image = image[:, ::-1]
                boxes = boxes[:, [2, 1, 0, 3]].copy()
                boxes[:, [0, 2]] = width - boxes[:, [0, 2]]
            roll = random.random()
            if roll < 0.25:  # night / dark entrance
                gamma = random.uniform(1.4, 2.4)
                lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255).astype(np.uint8)
                image = cv2.LUT(image, lut)
            elif roll < 0.5:
                image = cv2.convertScaleAbs(image, alpha=random.uniform(0.75, 1.25), beta=random.uniform(-20, 20))
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        keep = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
        boxes = boxes[keep]
        target = {"boxes": torch.from_numpy(boxes).float().reshape(-1, 4),
                  "labels": torch.ones(len(boxes), dtype=torch.int64)}
        return torch.from_numpy(rgb).permute(2, 0, 1), target


def collate(batch):
    return tuple(zip(*batch))


def evaluate(model, records, device, batch_size=8, workers=2, conf=0.05) -> dict:
    import torch

    from evaluation.detection_metrics import evaluate_detections

    dataset = PersonDataset(records, train=False)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         num_workers=workers, collate_fn=collate)
    model.eval()
    model.roi_heads.score_thresh = conf
    ground_truth, predictions = {}, {}
    index = 0
    with torch.inference_mode():
        for images, targets in loader:
            images = [image.to(device).float().div_(255) for image in images]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                outputs = model(images)
            for target, output in zip(targets, outputs):
                key = str(index)
                index += 1
                ground_truth[key] = [(0, box.tolist()) for box in target["boxes"]]
                predictions[key] = [(0, float(score), box.float().tolist())
                                    for box, score in zip(output["boxes"].cpu(), output["scores"].cpu())]
    metrics = evaluate_detections(ground_truth, predictions, {0: "person"})
    person = metrics["per_class"]["person"]
    # recall at the live confidence (0.25), the number the queue actually feels
    hits = total = 0
    from evaluation.detection_metrics import box_iou
    import numpy as np

    for key, gts in ground_truth.items():
        gt = np.asarray([box for _, box in gts]).reshape(-1, 4)
        pred = np.asarray([box for _, score, box in predictions[key] if score >= 0.25]).reshape(-1, 4)
        total += len(gt)
        if len(gt) and len(pred):
            hits += int((box_iou(gt, pred).max(axis=1) >= 0.5).sum())
    return {"ap50": person["ap50"], "ap50_95": person["ap50_95"],
            "recall_at_0.25": round(hits / total, 4) if total else None, "val_images": len(records)}


def main(argv=None) -> int:
    import torch

    from services.detectors import build_frcnn, save_frcnn_checkpoint

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--min-size", type=int, default=640)
    parser.add_argument("--max-size", type=int, default=1088)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--max-iters", type=int, default=0, help="stop each epoch after N iterations (tests)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-pretrained", action="store_true", help="no ImageNet backbone (tests only)")
    parser.add_argument("--fresh", action="store_true", help="ignore models/frcnn_person_last.pt")
    parser.add_argument("--data", default=str(DATA))
    args = parser.parse_args(argv)

    data = Path(args.data)
    if not (data / "train.jsonl").exists():
        print("Dataset absent: lancez d'abord scripts/prepare_person_dataset.py")
        return 2
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    if device.type == "cuda":
        # Multi-scale batches change shape at every iteration: cudnn.benchmark would
        # re-tune every convolution each time and make training many times slower.
        torch.backends.cudnn.benchmark = False
        free, total = torch.cuda.mem_get_info(device)
        print(f"GPU: {torch.cuda.get_device_name(device)} | VRAM libre {free / 2**30:.1f} / {total / 2**30:.1f} Go", flush=True)
    else:
        print("ATTENTION: entraînement sur CPU (très lent)")

    train_records = read_jsonl(data / "train.jsonl", args.train_limit)
    val_records = read_jsonl(data / "val.jsonl", args.val_limit) if (data / "val.jsonl").exists() else []
    print(f"Train: {len(train_records)} images | Val: {len(val_records)} images")

    model = build_frcnn(args.min_size, args.max_size, pretrained_backbone=not args.no_pretrained)
    model.transform.min_size = tuple(s for s in TRAIN_SIZES if s != args.min_size) + (args.min_size,)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    milestones = (max(1, round(args.epochs * 2 / 3)), max(1, round(args.epochs * 11 / 12)))

    start_epoch, best_ap, history, global_step = 0, -1.0, [], 0
    if LAST.exists() and not args.fresh:
        state = torch.load(LAST, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + (1 if state.get("epoch_complete") else 0)
        best_ap, history, global_step = state.get("best_ap", -1.0), state.get("history", []), state.get("step", 0)
        print(f"Reprise depuis {LAST.name}: époque {start_epoch + 1}/{args.epochs}")

    def lr_at(step: int, epoch: int) -> float:
        warm = min(1.0, (step + 1) / 1000)
        decay = 0.1 ** sum(epoch >= m for m in milestones)
        return args.lr * (0.001 + 0.999 * warm) * decay

    def save_last(epoch, complete):
        LAST.parent.mkdir(parents=True, exist_ok=True)
        tmp = LAST.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "epoch_complete": complete,
                    "best_ap": best_ap, "history": history, "step": global_step,
                    "args": vars(args)}, tmp)
        tmp.replace(LAST)

    loader = torch.utils.data.DataLoader(
        PersonDataset(train_records, train=True), batch_size=args.batch, shuffle=True,
        num_workers=args.workers, collate_fn=collate, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0, drop_last=True)
    iters_per_epoch = min(len(loader), args.max_iters) if args.max_iters else len(loader)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        started = last_print = last_save = time.time()
        running, count = 0.0, 0
        window_images, data_wait, fetched = 0, 0.0, time.time()
        for iteration, (images, targets) in enumerate(loader):
            if args.max_iters and iteration >= args.max_iters:
                break
            data_wait += time.time() - fetched
            window_images += len(images)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(global_step, epoch)
            images = [image.to(device, non_blocking=True).float().div_(255) for image in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                losses = model(images, targets)
                loss = sum(losses.values())
            if not math.isfinite(loss.item()):
                print(f"  perte non finie ({loss.item()}), lot ignoré")
                optimizer.zero_grad(set_to_none=True)
                fetched = time.time()
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            count += 1
            global_step += 1
            now = time.time()
            if now - last_print > 30 or iteration == iters_per_epoch - 1:
                speed = window_images / args.batch / max(now - last_print, 1e-6)  # recent speed
                vram = f" | VRAM {torch.cuda.max_memory_reserved(device) / 2**30:.1f} Go" if device.type == "cuda" else ""
                waiting = 100 * data_wait / max(now - last_print, 1e-6)
                eta = (iters_per_epoch - iteration - 1) / max(speed, 1e-6)
                print(f"  époque {epoch + 1}/{args.epochs} it {iteration + 1}/{iters_per_epoch} "
                      f"perte {running / max(count, 1):.3f} lr {lr_at(global_step, epoch):.5f} "
                      f"| {speed * args.batch:.1f} img/s | fin d'époque dans {eta / 60:.0f} min"
                      f"{vram} | attente images {waiting:.0f}%", flush=True)
                last_print, window_images, data_wait = now, 0, 0.0
            if now - last_save > 1800:  # safety save every 30 min
                save_last(epoch, False)
                last_save = now
            fetched = time.time()

        metrics = evaluate(model, val_records, device, workers=min(2, args.workers)) if val_records else {}
        entry = {"epoch": epoch + 1, "loss": round(running / max(count, 1), 4),
                 "minutes": round((time.time() - started) / 60, 1), **metrics}
        history.append(entry)
        print("  ->", json.dumps(entry), flush=True)
        ap = metrics.get("ap50") or 0.0
        if ap >= best_ap or not BEST.exists():
            best_ap = ap
            save_frcnn_checkpoint(BEST, model, args.min_size, args.max_size,
                                  metrics=dict(metrics, epoch=epoch + 1),
                                  trained_on=json.loads((data / "summary.json").read_text())
                                  if (data / "summary.json").exists() else {})
            print(f"  meilleur modèle -> {BEST.relative_to(ROOT)} (AP50 {ap:.3f})")
        save_last(epoch, True)
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        HISTORY.write_text(json.dumps({"best_ap50": best_ap, "epochs": history, "args": vars(args)}, indent=2),
                           encoding="utf-8")

    print(f"Terminé. Meilleur AP50 validation CrowdHuman: {best_ap:.3f}")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # avoids the Windows crash at interpreter exit seen with CUDA + workers
