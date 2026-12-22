"""Build "nobody here" images (and a few "someone here" ones) for the fixed terrace camera.

Why: every CrowdHuman image contains people, so the first Faster R-CNN never saw an
empty scene and invented customers on the empty terrace.

* The camera is fixed: over one minute, the per-pixel median keeps the furniture and
  drops whoever walks past. In each real frame, the areas that differ from that
  background are replaced by it. No detector decides what is "empty".
  (Limit: a person sitting still stays in the background. They are labelled by hand in
  config/terrace_notes.json, so look at the sheets when you add a clip.)
* People cut out of CrowdHuman (YOLO26n-seg masks checked against the human boxes) are
  pasted on the same terrace, so the model does not learn "this place = never anyone".
* Crops of CrowdHuman images that touch no annotated person or ignore region.

Splits never share a recording window:
  train / val = start / end of the long clips;  test = other recordings.

Output: data/datasets/empty_scenes/{train,val,test}.jsonl + planche_*.jpg to check by eye.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "data" / "datasets" / "empty_scenes"
CROWD = ROOT / "data" / "datasets" / "crowdhuman"
NOTES = ROOT / "config" / "terrace_notes.json"  # people who never move, found by eye


def remove_moving(frame: np.ndarray, background: np.ndarray, threshold: int = 22) -> np.ndarray:
    """Replace whatever differs from the static background (people, cars) by the background."""
    diff = cv2.absdiff(cv2.GaussianBlur(frame, (5, 5), 0), cv2.GaussianBlur(background, (5, 5), 0)).max(axis=2)
    mask = (diff > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((25, 25), np.uint8))
    out = frame.copy()
    out[mask > 0] = background[mask > 0]
    return out


def clip_scenes(path: Path, start: float, end: float, window: float, per_window: int, samples: int = 25):
    """Yield (clean frame, second) from the [start, end] fraction of a clip."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    first, last = start * total, end * total
    count = max(1, int((last - first) // window))
    length = (last - first) / count
    for index in range(count):
        frames = []
        for k in range(samples):
            second = first + length * (index + (k + 0.5) / samples)
            capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = capture.read()
            if ok:
                frames.append((second, frame))
        if len(frames) < 10:
            continue
        background = np.median(np.stack([f for _, f in frames]), axis=0).astype(np.uint8)
        for k in np.linspace(0, len(frames) - 1, per_window).astype(int):
            yield remove_moving(frames[k][1], background), frames[k][0]
    capture.release()


def person_height(foot_y: float, frame_height: int) -> float:
    """Rough standing height on this camera (90 px at y=260, 720p, growing towards the lens)."""
    scale = frame_height / 720.0
    return max(50.0, 90 + (foot_y / scale - 260) * 0.75) * scale


def paste_person(scene: np.ndarray, cutout: np.ndarray, rng: random.Random):
    """Paste one BGRA cut-out standing on the terrace; returns its box."""
    height, width = scene.shape[:2]
    foot = rng.uniform(0.36, 0.97) * height
    h = int(person_height(foot, height) * rng.uniform(0.75, 1.1))
    w = max(8, int(cutout.shape[1] * h / cutout.shape[0]))
    person = cv2.resize(cutout, (w, h), interpolation=cv2.INTER_AREA)
    x1, y1 = int(rng.uniform(0.02, 0.98) * width - w / 2), int(foot - h)
    sx, sy = max(0, -x1), max(0, -y1)
    person = person[sy:, sx:]
    x1, y1 = max(0, x1), max(0, y1)
    person = person[: height - y1, : width - x1]
    if person.shape[0] < 30 or person.shape[1] < 10:
        return None
    area = scene[y1:y1 + person.shape[0], x1:x1 + person.shape[1]]
    alpha = cv2.GaussianBlur(person[:, :, 3], (3, 3), 0).astype(np.float32)[:, :, None] / 255
    body = person[:, :, :3].astype(np.float32)
    visible = person[:, :, 3] > 128
    if visible.sum() < 200:
        return None
    # match the light of the place (night / shade), keeping some contrast
    gain = np.clip((area.mean() + 12) / (body[visible].mean() + 1), 0.25, 1.3)
    area[:] = np.clip(body * gain * alpha + area * (1 - alpha), 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(visible)
    return [float(x1 + xs.min()), float(y1 + ys.min()), float(x1 + xs.max() + 1), float(y1 + ys.max() + 1)]


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _overlap(a, b) -> bool:
    """True when a pasted person would hide part of someone already labelled."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    return w * h > 0.1 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def person_cutouts(annotation: Path, count: int, seed: int, weights: Path, device: str) -> list[np.ndarray]:
    from ultralytics import YOLO

    from prepare_person_dataset import parse_odgt_line

    model = YOLO(str(weights))
    lines = [line for line in annotation.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(seed).shuffle(lines)
    cutouts = []
    for line in lines:
        if len(cutouts) >= count:
            break
        item = json.loads(line)
        truth = parse_odgt_line(item)
        if not 1 <= len(truth) <= 6:
            continue
        image = cv2.imread(str(CROWD / "Images" / f"{item['ID']}.jpg"))
        if image is None:
            continue
        result = model.predict(image, conf=0.7, classes=[0], imgsz=640, device=device,
                               retina_masks=True, verbose=False)[0]
        if result.masks is None:
            continue
        for box, mask in zip(result.boxes.xyxy.cpu().numpy(), result.masks.data.cpu().numpy()):
            x1, y1, x2, y2 = (int(v) for v in box)
            ratio = (y2 - y1) / max(1, x2 - x1)
            if y2 - y1 < 160 or not 1.2 <= ratio <= 4.5 or y2 > image.shape[0] - 4:
                continue
            if max((_iou(box, t) for t in truth), default=0) < 0.75:
                continue
            alpha = (mask[y1:y2, x1:x2] > 0.5).astype(np.uint8) * 255
            cutouts.append(np.dstack([image[y1:y2, x1:x2], alpha]))
            break
    return cutouts


def crowdhuman_background(annotation: Path, count: int, seed: int, out: Path) -> list[dict]:
    """Crops with no annotated person at all (full boxes, ignore regions included)."""
    rng = random.Random(seed)
    lines = [line for line in annotation.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng.shuffle(lines)
    records = []
    for line in lines:
        if len(records) >= count:
            break
        item = json.loads(line)
        image = cv2.imread(str(CROWD / "Images" / f"{item['ID']}.jpg"))
        if image is None:
            continue
        height, width = image.shape[:2]
        boxes = []
        for g in item.get("gtboxes", []):
            for key in ("fbox", "vbox"):
                if g.get(key):
                    x, y, w, h = g[key]
                    boxes.append((x - 8, y - 8, x + w + 8, y + h + 8))
        for _ in range(25):
            w = int(rng.uniform(0.35, 0.8) * width)
            h = int(w * rng.uniform(0.55, 0.9))
            if h > height or w < 300 or h < 200:
                continue
            x, y = rng.randint(0, width - w), rng.randint(0, height - h)
            if all(b[2] <= x or b[0] >= x + w or b[3] <= y or b[1] >= y + h for b in boxes):
                path = out / f"fond_{item['ID'].replace(',', '_')}.jpg"
                cv2.imwrite(str(path), image[y:y + h, x:x + w], [cv2.IMWRITE_JPEG_QUALITY, 95])
                records.append(_record(path, w, h, [], "crowdhuman_background"))
                break
    return records


def _record(path: Path, width: int, height: int, boxes, source: str) -> dict:
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        name = str(path)
    return {"image": name, "width": width, "height": height,
            "boxes": [[round(v, 1) for v in b] for b in boxes], "source": source}


def sheet(records: list[dict], path: Path, cols: int = 4, rows: int = 5) -> None:
    if not records:
        return
    chosen = [records[i] for i in np.linspace(0, len(records) - 1, min(cols * rows, len(records))).astype(int)]
    canvas = np.zeros((rows * 270, cols * 480, 3), np.uint8)
    for i, record in enumerate(chosen):
        image = cv2.imread(str(ROOT / record["image"]))
        for x1, y1, x2, y2 in record["boxes"]:
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
        r, c = divmod(i, cols)
        canvas[r * 270:(r + 1) * 270, c * 480:(c + 1) * 480] = cv2.resize(image, (480, 270))
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--long", nargs="+", required=True, help="clips split into train (start) and val (end)")
    parser.add_argument("--test", nargs="+", required=True, help="other recordings, only used for the test")
    parser.add_argument("--per-clip", type=int, default=150, help="empty training frames per long clip")
    parser.add_argument("--cutouts", type=int, default=300)
    parser.add_argument("--backgrounds", type=int, default=1500)
    parser.add_argument("--seg", default=str(ROOT / "models" / "yolo26n-seg.pt"))
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)

    images = OUT / "images"
    images.mkdir(parents=True, exist_ok=True)
    notes = json.loads(NOTES.read_text(encoding="utf-8")) if NOTES.is_file() else {}
    rng = random.Random(3)
    plans = {
        "train": [(Path(p), 0.0, 0.65, args.per_clip) for p in args.long],
        "val": [(Path(p), 0.72, 1.0, 40) for p in args.long],
        "test": [(Path(p), 0.0, 1.0, 40) for p in args.test],
    }
    for clips in plans.values():
        for path, *_ in clips:
            if not path.is_file():
                raise SystemExit(f"Clip introuvable: {path}")
    # people pasted in val/test never come from the images used for training
    print("1/3 Découpe des personnes (CrowdHuman)", flush=True)
    seg = Path(args.seg)
    people = {
        "train": person_cutouts(CROWD / "annotation_train.odgt", args.cutouts, 11, seg, args.device),
        "val": person_cutouts(CROWD / "annotation_val.odgt", 60, 12, seg, args.device),
    }
    half = len(people["val"]) // 2
    people["test"], people["val"] = people["val"][half:], people["val"][:half]
    print("   ", {k: len(v) for k, v in people.items()}, flush=True)

    summary = {}
    for split, clips in plans.items():
        print(f"2/3 Terrasse: {split}", flush=True)
        records = []
        for path, start, end, count in clips:
            capture = cv2.VideoCapture(str(path))
            duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / (capture.get(cv2.CAP_PROP_FPS) or 30)
            capture.release()
            note = notes.get(path.stem, {})
            seated = note.get("people", [])
            start = max(start, note.get("skip_before", 0) / max(duration, 1))
            seconds = duration * (end - start)
            windows = max(1, int(seconds // 40))
            tag = f"{path.parent.name}_{path.stem}"
            for index, (scene, second) in enumerate(clip_scenes(path, start, end, 40, max(1, round(count / windows)))):
                height, width = scene.shape[:2]
                name = images / f"{split}_{tag}_{index:04d}_vide.jpg"
                cv2.imwrite(str(name), scene, [cv2.IMWRITE_JPEG_QUALITY, 95])
                records.append(_record(name, width, height, seated, "terrace_empty"))
                if not people[split]:
                    continue
                boxes, busy = [list(map(float, b)) for b in seated], scene.copy()
                for _ in range(rng.randint(1, 3)):
                    before = busy.copy()
                    box = paste_person(busy, rng.choice(people[split]), rng)
                    if box is None or any(_overlap(box, other) for other in boxes):
                        busy = before
                        continue
                    boxes.append(box)
                if len(boxes) > len(seated):
                    name = images / f"{split}_{tag}_{index:04d}_gens.jpg"
                    cv2.imwrite(str(name), busy, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    records.append(_record(name, width, height, boxes, "terrace_people"))
        sheet([r for r in records if r["source"] == "terrace_empty"], OUT / f"planche_{split}_vide.jpg")
        sheet([r for r in records if r["source"] == "terrace_people"], OUT / f"planche_{split}_gens.jpg")
        if split == "train" and args.backgrounds:
            print("3/3 Fonds sans personne (CrowdHuman)", flush=True)
            records += crowdhuman_background(CROWD / "annotation_train.odgt", args.backgrounds, 21, images)
        with (OUT / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        counts: dict[str, int] = {}
        for record in records:
            counts[record["source"]] = counts.get(record["source"], 0) + 1
        summary[split] = counts
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
