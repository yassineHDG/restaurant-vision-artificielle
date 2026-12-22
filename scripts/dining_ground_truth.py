"""Per-table counting error in the dining room (hand-over, pages 6-7).

1. extract  - runs the dining pipeline on a video and, every N seconds, saves a
              clean image with the table outlines (no detection boxes, so the
              person counting by hand is not influenced) plus what the system
              counted per table. Also writes comptage.html: a page that shows
              each image with one box per table to type the real count.
2. (you)    - open comptage.html, type how many CUSTOMERS sit at each table
              (staff not counted), click "Télécharger comptage.csv" and put the
              file in the same folder (or pass --sheet).
3. score    - compares your counts with the system: mean absolute error per
              table and overall, exact counts, occupied/empty accuracy.

  python scripts/dining_ground_truth.py extract --video videos/raw/salle.mp4
  python scripts/dining_ground_truth.py score --dir data/ground_truth/dining/salle
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

OUT_ROOT = ROOT / "data" / "ground_truth" / "dining"


class _NoDatabaseOccupancy:
    """Occupancy timer without database writes (this tool only measures counts)."""

    def __init__(self):
        self.started = {}

    def update(self, name, count, video_time):
        if count > 0:
            self.started.setdefault(name, video_time)
            return video_time - self.started[name]
        self.started.pop(name, None)
        return None

    def begin_run(self):
        self.started.clear()


def dining_camera() -> dict:
    """Dining camera with its SAVED table polygons. The live site drops them when the
    source differs from the calibration source; here the video must be a recording of
    that same camera (scripts/record_live.py), so the saved polygons apply."""
    from cameras import load_camera_config

    return next(c for c in load_camera_config()["cameras"] if c["role"] == "dining")


def default_video() -> Path | None:
    recordings = sorted((ROOT / "videos" / "raw").glob("dining-live-*.mp4"), key=lambda p: p.stat().st_mtime)
    full = [p for p in recordings if p.stem.endswith("-full")]
    return (full or recordings or [None])[-1]


def draw_tables(frame, tables):
    import cv2
    import numpy as np

    from services.video_processor import scale_points

    image = frame.copy()
    height, width = image.shape[:2]
    shapes = [(str(t["id"]), np.asarray(scale_points(t["counting_polygon"], width, height), dtype=np.int32))
              for t in tables]
    for _, points in shapes:
        cv2.polylines(image, [points], True, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.polylines(image, [points], True, (40, 40, 40), 1, cv2.LINE_AA)
    for label, points in shapes:  # labels last, so no outline covers a name
        x, y = points[:, 0].min(), max(18, points[:, 1].min() - 8)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(image, (int(x), int(y) - th - 6), (int(x) + tw + 8, int(y) + 4), (20, 20, 20), -1)
        cv2.putText(image, label, (int(x) + 4, int(y) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return image


def extract(args) -> int:
    import cv2

    from config import settings
    from services.detectors import load_detector
    from services.video_processor import VideoProcessor

    video = Path(args.video) if args.video else default_video()
    if video is None:
        print("Aucun enregistrement de la salle: lancez d'abord scripts/record_live.py --seconds 360")
        return 2
    if not video.is_absolute():
        video = ROOT / video
    if not video.exists():
        print(f"Vidéo introuvable: {video}")
        return 2
    camera = dining_camera()
    print(f"Vidéo: {video.name} | tables calibrées sur: {camera.get('calibration_source', '?')}")
    print("La vidéo doit venir de cette même caméra, sinon les contours ne tombent pas sur les tables.")
    tables = camera.get("regions", {}).get("tables", [])
    if not tables:
        print("Aucune table calibrée pour la caméra de salle (config/cameras.json).")
        return 2
    out = Path(args.out) if args.out else OUT_ROOT / video.stem
    (out / "images").mkdir(parents=True, exist_ok=True)

    model_path = args.model or settings.MODEL_PATH
    model = load_detector(model_path, device=settings.DEVICE, half=settings.HALF_PRECISION)
    processor = VideoProcessor(model=model, frame_rate=args.fps, camera_config=camera)
    processor.occupancy = _NoDatabaseOccupancy()

    capture = cv2.VideoCapture(str(video))
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(source_fps / args.fps))
    next_sample, samples, index = args.start, [], 0
    kwargs = dict(conf=settings.CONF, iou=settings.IOU, imgsz=settings.IMGSZ, device=settings.DEVICE,
                  classes=[0], verbose=False)
    while len(samples) < args.count:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step:
            index += 1
            continue
        t = index / source_fps
        index += 1
        if t < args.start - 10:  # let the tracker warm up 10 s before the first sample
            continue
        clean = frame.copy()  # process_result may draw on the frame it receives
        result = model.predict(frame, **kwargs)[0]
        _, stats = processor.process_result(frame, result, t)
        if t + 1e-6 >= next_sample:
            name = f"frame_{len(samples) + 1:03d}.jpg"
            cv2.imwrite(str(out / "images" / name), draw_tables(clean, tables), [cv2.IMWRITE_JPEG_QUALITY, 90])
            samples.append({"image": name, "time_s": round(t, 1),
                            **{tid: int(stats["table_counts"].get(tid, 0)) for tid in (x["id"] for x in tables)}})
            print(f"  {name}  t={t:6.1f}s  système: {sum(stats['table_counts'].values())} client(s)", flush=True)
            next_sample += args.every
    capture.release()
    if not samples:
        print("Aucune image extraite (vidéo trop courte ?).")
        return 2

    table_ids = [t["id"] for t in tables]
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "time_s", *table_ids])
        writer.writeheader()
        writer.writerows(samples)
    (out / "meta.json").write_text(json.dumps({
        "video": str(video), "model": str(model_path), "imgsz": settings.IMGSZ, "conf": settings.CONF,
        "every_seconds": args.every, "tables": {t["id"]: t["capacity"] for t in tables},
        "created_at": datetime.now().isoformat(timespec="seconds")}, indent=2), encoding="utf-8")
    write_form(out, [s["image"] for s in samples], [s["time_s"] for s in samples], tables)
    print(f"\n{len(samples)} images dans {out}")
    print(f"Ouvrez {out / 'comptage.html'} et comptez les clients assis à chaque table.")
    return 0


def write_form(out: Path, images: list[str], times: list[float], tables: list[dict]) -> None:
    data = json.dumps({"images": images, "times": times,
                       "tables": [{"id": t["id"], "capacity": t["capacity"]} for t in tables]})
    html = """<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>Comptage par table</title>
<style>
body{margin:0;font:14px system-ui,Segoe UI,sans-serif;background:#f3f6f6;color:#152024}
main{display:grid;grid-template-columns:1fr 300px;gap:16px;padding:16px;max-width:1500px;margin:auto}
img{width:100%;border-radius:8px;background:#000}
aside{background:#fff;border:1px solid #dfe6e5;border-radius:8px;padding:14px;align-self:start;position:sticky;top:16px}
h1{font-size:16px;margin:0 0 4px}p{color:#667579;margin:0 0 12px;font-size:12px}
label{display:flex;justify-content:space-between;align-items:center;margin:6px 0;font-weight:600}
input{width:70px;padding:6px;font-size:16px;border:1px solid #cad5d3;border-radius:6px;text-align:center}
input:focus{outline:2px solid #0f766e}
.nav{display:flex;gap:8px;margin:14px 0}
button{flex:1;padding:9px;border:1px solid #cad5d3;border-radius:6px;background:#fff;font-weight:700;cursor:pointer}
button.primary{background:#0f766e;color:#fff;border-color:#0f766e}
.progress{font-size:12px;color:#667579}
</style></head><body><main>
<div><img id="img" alt="Image à compter"></div>
<aside>
<h1 id="title"></h1>
<p>Comptez les <b>clients assis ou à la table</b> (pas le staff). Tab pour passer à la table suivante, Entrée pour l'image suivante.</p>
<form id="form"></form>
<div class="nav"><button type="button" id="prev">← Précédente</button><button type="button" id="next">Suivante →</button></div>
<p class="progress" id="progress"></p>
<div class="nav"><button type="button" class="primary" id="save">Télécharger comptage.csv</button></div>
<p>Placez le fichier téléchargé dans ce dossier, puis lancez le calcul de l'erreur.</p>
</aside></main>
<script>
const DATA = __DATA__;
const KEY = "comptage:" + location.pathname;
let counts = {}; try { counts = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let i = 0;
const form = document.getElementById("form");
function persist(){ try { localStorage.setItem(KEY, JSON.stringify(counts)); } catch (e) {} }
function show(){
  const name = DATA.images[i];
  document.getElementById("img").src = "images/" + name;
  document.getElementById("title").textContent = `Image ${i+1} / ${DATA.images.length} · ${DATA.times[i]} s`;
  form.replaceChildren();
  DATA.tables.forEach((t, k) => {
    const label = document.createElement("label"); label.textContent = `${t.id} (max ${t.capacity})`;
    const input = document.createElement("input"); input.type = "number"; input.min = 0; input.max = 20;
    input.value = (counts[name] || {})[t.id] ?? "";
    input.addEventListener("input", () => { counts[name] = counts[name] || {}; counts[name][t.id] = input.value; persist(); updateProgress(); });
    label.appendChild(input); form.appendChild(label); if (k === 0) setTimeout(() => input.focus(), 0);
  });
  updateProgress();
}
function done(name){ const c = counts[name] || {}; return DATA.tables.every(t => c[t.id] !== undefined && c[t.id] !== ""); }
function updateProgress(){ document.getElementById("progress").textContent = `${DATA.images.filter(done).length} / ${DATA.images.length} images complètes`; }
form.addEventListener("submit", e => { e.preventDefault(); if (i < DATA.images.length - 1) { i++; show(); } });
form.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); if (i < DATA.images.length - 1) { i++; show(); } } });
document.getElementById("prev").onclick = () => { if (i > 0) { i--; show(); } };
document.getElementById("next").onclick = () => { if (i < DATA.images.length - 1) { i++; show(); } };
document.getElementById("save").onclick = () => {
  const head = ["image", "time_s", ...DATA.tables.map(t => t.id)];
  const rows = DATA.images.map((name, k) => [name, DATA.times[k], ...DATA.tables.map(t => (counts[name] || {})[t.id] ?? "")]);
  const csv = [head, ...rows].map(r => r.join(",")).join("\\n") + "\\n";
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
  a.download = "comptage.csv"; a.click();
};
show();
</script></body></html>"""
    (out / "comptage.html").write_text(html.replace("__DATA__", data), encoding="utf-8")
    with (out / "comptage.csv.modele").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "time_s", *[t["id"] for t in tables]])
        for name, t in zip(images, times):
            writer.writerow([name, t, *[""] * len(tables)])


def score(args) -> int:
    folder = Path(args.dir)
    sheet = Path(args.sheet) if args.sheet else folder / "comptage.csv"
    if not sheet.exists():
        print(f"Feuille de comptage introuvable: {sheet}")
        return 2
    with (folder / "predictions.csv").open(encoding="utf-8") as handle:
        predicted = {row["image"]: row for row in csv.DictReader(handle)}
    with sheet.open(encoding="utf-8-sig") as handle:
        truth_rows = list(csv.DictReader(handle))
    tables = [key for key in truth_rows[0] if key not in ("image", "time_s")]
    per_table = {t: {"abs": 0.0, "n": 0, "exact": 0, "occ_ok": 0, "truth": 0, "pred": 0} for t in tables}
    images = 0
    for row in truth_rows:
        if row["image"] not in predicted or any(str(row[t]).strip() == "" for t in tables):
            continue  # incomplete line: skipped
        images += 1
        for t in tables:
            truth, pred = int(float(row[t])), int(float(predicted[row["image"]][t]))
            stats = per_table[t]
            stats["abs"] += abs(pred - truth)
            stats["n"] += 1
            stats["exact"] += int(pred == truth)
            stats["occ_ok"] += int((pred > 0) == (truth > 0))
            stats["truth"] += truth
            stats["pred"] += pred
    if not images:
        print("Aucune ligne complète dans la feuille.")
        return 2
    report = {"images": images, "sheet": str(sheet), "tables": {}}
    for t, s in per_table.items():
        report["tables"][t] = {"mae": round(s["abs"] / s["n"], 3), "exact_rate": round(s["exact"] / s["n"], 3),
                               "occupied_accuracy": round(s["occ_ok"] / s["n"], 3),
                               "true_guests": s["truth"], "counted_guests": s["pred"]}
    n = sum(s["n"] for s in per_table.values())
    report["overall"] = {
        "mae_per_table": round(sum(s["abs"] for s in per_table.values()) / n, 3),
        "exact_rate": round(sum(s["exact"] for s in per_table.values()) / n, 3),
        "occupied_accuracy": round(sum(s["occ_ok"] for s in per_table.values()) / n, 3),
        "true_guests": sum(s["truth"] for s in per_table.values()),
        "counted_guests": sum(s["pred"] for s in per_table.values()),
    }
    meta_path = folder / "meta.json"
    if meta_path.exists():
        report["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
    (folder / "score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [f"# Comptage par table — {folder.name}", "",
             f"{images} images comptées à la main, une toutes les {report.get('meta', {}).get('every_seconds', '?')} s.", "",
             "| Table | Erreur moyenne (MAE) | Compte exact | Occupé/vide juste | Clients réels | Clients comptés |",
             "|---|---|---|---|---|---|"]
    for t, r in report["tables"].items():
        lines.append(f"| {t} | {r['mae']} | {r['exact_rate']:.0%} | {r['occupied_accuracy']:.0%} | "
                     f"{r['true_guests']} | {r['counted_guests']} |")
    o = report["overall"]
    lines.append(f"| **Toutes** | **{o['mae_per_table']}** | **{o['exact_rate']:.0%}** | "
                 f"**{o['occupied_accuracy']:.0%}** | **{o['true_guests']}** | **{o['counted_guests']}** |")
    (folder / "RESULTATS_COMPTAGE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bench = ROOT / "data" / "benchmarks"
    bench.mkdir(parents=True, exist_ok=True)
    (bench / "dining-count-latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    ex = commands.add_parser("extract")
    ex.add_argument("--video", default="")
    ex.add_argument("--out", default="")
    ex.add_argument("--model", default="", help="default: MODEL_PATH (use models/frcnn_person.pt for Faster R-CNN)")
    ex.add_argument("--every", type=float, default=10.0, help="seconds between images")
    ex.add_argument("--count", type=int, default=30)
    ex.add_argument("--start", type=float, default=10.0)
    ex.add_argument("--fps", type=float, default=10.0)
    sc = commands.add_parser("score")
    sc.add_argument("--dir", required=True)
    sc.add_argument("--sheet", default="")
    args = parser.parse_args(argv)
    return extract(args) if args.command == "extract" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
