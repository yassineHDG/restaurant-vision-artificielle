"""Download CrowdHuman and build the Faster R-CNN person-detection dataset.

Sources (all public, fetched by this script):
  * CrowdHuman (train 15 000 images, val 4 370) - crowded scenes, every person
    boxed even when partly hidden. Licence CC BY-NC 4.0 (research / school use).
    Downloaded from the HuggingFace mirror, with the official Google Drive as fallback.
  * CAVIAR front-view clips of the TRAIN split (already used by the project);
    the 7 TEST clips are never used here, they stay for the benchmark.
  * Optional: your own labelled frames in YOLO format (--extra-dir with
    images/*.jpg and labels/*.txt, class 0 = person).

Output (data/datasets/person_frcnn/):
  train.jsonl, val.jsonl   one image per line: {"image", "width", "height", "boxes": [[x1,y1,x2,y2],...]}
  summary.json             counts per source

Usage:
  python scripts/prepare_person_dataset.py               # download + build
  python scripts/prepare_person_dataset.py --skip-download   # files already in data/datasets/crowdhuman
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

CROWD_DIR = ROOT / "data" / "datasets" / "crowdhuman"
CAVIAR_RAW = ROOT / "data" / "datasets" / "caviar" / "raw"
OUT_DIR = ROOT / "data" / "datasets" / "person_frcnn"

HF_REPO = "ShantyCam/crowdhuman"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
GDRIVE_IDS = {
    "CrowdHuman_train01.zip": "134QOvaatwKdy0iIeNqA_p-xkAhkV4F8Y",
    "CrowdHuman_train02.zip": "17evzPh7gc1JBNvnW1ENXLy5Kr4Q_Nnla",
    "CrowdHuman_train03.zip": "1tdp0UCgxrqy1B6p8LkR-Iy0aIJ8l4fJW",
    "CrowdHuman_val.zip": "18jFI789CoHTppQ7vmRSFEdnGaSQZ4YzO",
    "annotation_train.odgt": "1UUTea5mYqvlUObsC1Z8CFldHJAtLtMX3",
    "annotation_val.odgt": "10WIRwu8ju8GRLuCkZ_vT6hnNxs5ptwoL",
}
ANNOTATIONS = ["annotation_train.odgt", "annotation_val.odgt"]
ZIPS = ["CrowdHuman_train01.zip", "CrowdHuman_train02.zip", "CrowdHuman_train03.zip", "CrowdHuman_val.zip"]


# ----------------------------------------------------------------- download
def _human(n: float) -> str:
    for unit in ("o", "Ko", "Mo", "Go"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} To"


def _hf_paths() -> dict[str, str]:
    """Map file name -> path inside the HF repo (handles files kept in a subfolder)."""
    import requests

    try:
        response = requests.get(f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main",
                                params={"recursive": "true"}, timeout=30)
        response.raise_for_status()
        return {Path(item["path"]).name: item["path"] for item in response.json() if item.get("type") == "file"}
    except Exception as exc:
        print(f"  (liste HuggingFace indisponible: {exc}; essai des chemins à la racine)")
        return {}


def _download_http(url: str, dest: Path, retries: int = 8) -> bool:
    """Resumable download (HTTP Range) into dest; returns True when complete."""
    import requests

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        done = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={done}-"} if done else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as response:
                if response.status_code == 416:  # already complete
                    part.replace(dest)
                    return True
                if response.status_code == 404:
                    return False
                response.raise_for_status()
                if done and response.status_code == 200:  # server ignored Range: restart
                    done = 0
                    part.unlink(missing_ok=True)
                total = int(response.headers.get("Content-Length", 0)) + done
                mode = "ab" if done else "wb"
                last = time.time()
                with part.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        handle.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 5:
                            pct = f"{100 * done / total:.1f}%" if total else ""
                            print(f"    {dest.name}: {_human(done)} / {_human(total)} {pct}", flush=True)
                            last = time.time()
                if total and done < total:
                    raise IOError(f"connexion coupée à {_human(done)} / {_human(total)}")
            part.replace(dest)
            return True
        except Exception as exc:
            print(f"    tentative {attempt}/{retries} interrompue: {exc}")
            time.sleep(min(60, 5 * attempt))
    return False


def _download_gdrive(name: str, dest: Path) -> bool:
    try:
        import gdown
    except ImportError:
        print("    gdown absent (uv pip install gdown)")
        return False
    try:
        out = gdown.download(id=GDRIVE_IDS[name], output=str(dest), quiet=False, resume=True)
        return bool(out) and dest.exists() and dest.stat().st_size > 0
    except Exception as exc:
        print(f"    Google Drive a refusé {name}: {exc}")
        return False


def _valid(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    if path.suffix == ".zip":
        try:
            with zipfile.ZipFile(path) as archive:
                return len(archive.namelist()) > 0
        except zipfile.BadZipFile:
            return False
    with path.open("rb") as handle:
        return handle.read(1) == b"{"


def download_crowdhuman(source: str = "auto") -> None:
    CROWD_DIR.mkdir(parents=True, exist_ok=True)
    needed = list(ANNOTATIONS)
    needed += [name for name in ZIPS if not (CROWD_DIR / f".extracted_{name}").exists()]
    hf_paths = _hf_paths() if source in ("auto", "hf") else {}
    for name in needed:
        dest = CROWD_DIR / name
        if _valid(dest):
            print(f"  ✓ {name} déjà présent")
            continue
        dest.unlink(missing_ok=True)
        print(f"  ↓ {name}")
        ok = False
        if source in ("auto", "hf"):
            ok = _download_http(HF_BASE + hf_paths.get(name, name), dest) and _valid(dest)
            if not ok:
                print("    HuggingFace a échoué")
        if not ok and source in ("auto", "gdrive"):
            print("    essai Google Drive")
            ok = _download_gdrive(name, dest) and _valid(dest)
        if not ok:
            raise SystemExit(
                f"\nImpossible de télécharger {name}.\n"
                f"Téléchargez-le à la main (https://www.crowdhuman.org/download.html ou\n"
                f"https://huggingface.co/datasets/{HF_REPO}) et placez-le dans\n  {CROWD_DIR}\n"
                f"puis relancez: le script reprend là où il s'est arrêté.")


def extract_crowdhuman(delete_zips: bool = False) -> None:
    images = CROWD_DIR / "Images"
    images.mkdir(parents=True, exist_ok=True)
    for name in ZIPS:
        marker = CROWD_DIR / f".extracted_{name}"
        if marker.exists():
            continue
        archive_path = CROWD_DIR / name
        print(f"  ⇲ extraction {name}")
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                target = images / Path(member.filename).name
                if not target.exists():
                    with archive.open(member) as src, target.open("wb") as dst:
                        while chunk := src.read(1 << 20):
                            dst.write(chunk)
        marker.write_text("ok", encoding="utf-8")
        if delete_zips:
            archive_path.unlink(missing_ok=True)


# ------------------------------------------------------------- annotations
def parse_odgt_line(record: dict, min_height: float = 8.0) -> list[list[float]]:
    """Visible boxes of real people (ignore regions, masks and tiny boxes dropped)."""
    boxes = []
    for item in record.get("gtboxes", []):
        if item.get("tag") != "person":
            continue
        if int(item.get("extra", {}).get("ignore", 0)) == 1:
            continue
        x, y, w, h = item.get("vbox") or item.get("fbox")
        if w <= 1 or h < min_height:
            continue
        boxes.append([float(x), float(y), float(x + w), float(y + h)])
    return boxes


def _clip(boxes, width, height, min_size=2.0):
    out = []
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(width), x2), min(float(height), y2)
        if x2 - x1 >= min_size and y2 - y1 >= min_size:
            out.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
    return out


def crowdhuman_records(annotation: Path, limit: int = 0, seed: int = 0) -> list[dict]:
    from PIL import Image

    lines = [line for line in annotation.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        random.Random(seed).shuffle(lines)
        lines = lines[:limit]
    records = []
    for line in lines:
        item = json.loads(line)
        image = CROWD_DIR / "Images" / f"{item['ID']}.jpg"
        if not image.exists():
            continue
        with Image.open(image) as handle:
            width, height = handle.size
        boxes = _clip(parse_odgt_line(item), width, height)
        if boxes:
            records.append({"image": str(image.relative_to(ROOT)), "width": width, "height": height,
                            "boxes": boxes, "source": "crowdhuman"})
    return records


def caviar_records(stride: int = 10, repeat: int = 1) -> list[dict]:
    import cv2

    from public_datasets.caviar import CLIPS, TEST_CLIPS, parse_ground_truth

    frames_dir = OUT_DIR / "caviar_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for clip, xml in CLIPS.items():
        video, gt = CAVIAR_RAW / f"{clip}.mpg", CAVIAR_RAW / xml
        if clip in TEST_CLIPS or not video.exists() or not gt.exists():
            continue
        truth = parse_ground_truth(gt)
        capture = cv2.VideoCapture(str(video))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % stride == 0 and index in truth:
                height, width = frame.shape[:2]
                boxes = _clip([obj["xyxy"] for obj in truth[index]], width, height)
                path = frames_dir / f"{clip}_{index:05d}.jpg"
                if not path.exists():
                    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                record = {"image": str(path.relative_to(ROOT)), "width": width, "height": height,
                          "boxes": boxes, "source": "caviar"}
                records.extend([record] * repeat)
            index += 1
        capture.release()
        print(f"  CAVIAR {clip}: {index} images lues")
    return records


def yolo_folder_records(folder: Path, repeat: int = 3) -> list[dict]:
    from PIL import Image

    records = []
    for image in sorted((folder / "images").glob("*")):
        if image.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        label = folder / "labels" / f"{image.stem}.txt"
        with Image.open(image) as handle:
            width, height = handle.size
        boxes = []
        if label.exists():
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5 and int(float(parts[0])) == 0:
                    cx, cy, w, h = (float(v) for v in parts[1:5])
                    boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                                  (cx + w / 2) * width, (cy + h / 2) * height])
        try:
            rel = str(image.relative_to(ROOT))
        except ValueError:
            rel = str(image)
        records.extend([{"image": rel, "width": width, "height": height,
                         "boxes": _clip(boxes, width, height), "source": "extra"}] * repeat)
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--source", default="auto", choices=["auto", "hf", "gdrive"])
    parser.add_argument("--delete-zips", action="store_true", help="free ~11 GB after extraction")
    parser.add_argument("--train-images", type=int, default=0, help="limit CrowdHuman train images (0 = all 15 000)")
    parser.add_argument("--val-images", type=int, default=1000)
    parser.add_argument("--caviar-stride", type=int, default=10)
    parser.add_argument("--extra-dir", default="", help="YOLO-format folder with your own labelled frames")
    args = parser.parse_args(argv)

    print("1/3 CrowdHuman")
    if not args.skip_download:
        download_crowdhuman(args.source)
    extract_crowdhuman(args.delete_zips)

    print("2/3 Annotations")
    train = crowdhuman_records(CROWD_DIR / "annotation_train.odgt", args.train_images, seed=1)
    val = crowdhuman_records(CROWD_DIR / "annotation_val.odgt", args.val_images, seed=2)
    counts = {"crowdhuman_train": len(train), "crowdhuman_val": len(val)}
    caviar = caviar_records(args.caviar_stride)
    if not caviar:
        print("  (CAVIAR absent: lancez scripts/download_caviar.py --accept-license pour l'ajouter)")
    train += caviar
    counts["caviar_train_samples"] = len(caviar)
    if args.extra_dir:
        extra = yolo_folder_records(Path(args.extra_dir))
        train += extra
        counts["extra_samples"] = len(extra)
    if not train:
        raise SystemExit("Aucune image d'entraînement trouvée.")

    print("3/3 Écriture")
    random.Random(0).shuffle(train)
    write_jsonl(OUT_DIR / "train.jsonl", train)
    write_jsonl(OUT_DIR / "val.jsonl", val)
    counts["train_boxes"] = sum(len(r["boxes"]) for r in train)
    counts["val_boxes"] = sum(len(r["boxes"]) for r in val)
    (OUT_DIR / "summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
