"""Train the passerby / waiting trajectory classifiers (GBM baseline + GRU on GPU).

Data
----
* synthetic scenarios (exact labels, unlimited): train seeds and validation seeds are
  disjoint, and both are disjoint from the evaluation seeds of eval_entrance.py;
* CAVIAR ground-truth trajectories when the XML files are present
  (``movement`` INACTIVE/ACTIVE = waiting, WALKING/RUNNING = passerby), split by clip.

Labels are the *intent* the entrance needs: points of a passerby are always
``passerby`` (even a short hesitation), points of a customer are ``waiting`` while he
stands and ``passerby`` while he walks.

Outputs: models/trajectory_gbm.joblib, models/trajectory_gru.pt and a report in
data/benchmarks/trajectory-training-*.{json,md}. Then the business comparison:

    uv run python scripts/train_trajectory_model.py                    # GPU if available
    uv run python scripts/train_trajectory_model.py --scenarios 400 --epochs 60
    uv run python scripts/eval_entrance.py synthetic --models models/trajectory_gbm.joblib,models/trajectory_gru.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from services.trajectory import (  # noqa: E402
    CLASS_INDEX,
    CLASSES,
    FEATURE_NAMES,
    WINDOW_SECONDS,
    sliding_windows,
)

TRAIN_SEED, VAL_SEED = 5000, 6000  # eval_entrance.py uses 1000+, grouping tuning used 2000+


def synthetic_windows(first_seed: int, count: int, duration: float = 180.0):
    from simulation.entrance_scenarios import random_scenario, render

    features, sequences, labels = [], [], []
    for seed in range(first_seed, first_seed + count):
        rendered = render(random_scenario(seed, duration))
        kinds = {person["gt_id"]: person["kind"] for person in rendered["ground_truth"]["persons"]}
        tracks = defaultdict(list)
        for frame in rendered["frames"]:
            for person in frame["people"]:
                kind = kinds[person["gt_id"]]
                if kind == "staff":
                    continue
                label = person["gt_label"] if kind == "waiting" else "passerby"
                x1, y1, x2, y2 = person["xyxy"]
                tracks[person["track_id"]].append(((frame["t"], person["center"][0], person["center"][1], y2 - y1), label))
        for items in tracks.values():
            points = [item[0] for item in items]
            point_labels = [item[1] for item in items]
            for feature, sequence, label in sliding_windows(points, point_labels):
                features.append(feature)
                sequences.append(sequence)
                labels.append(CLASS_INDEX[label])
    return _stack(features, sequences, labels)


def caviar_windows(split: str):
    from public_datasets.caviar import CLIPS, TEST_CLIPS, frame_labels, gt_tracks, parse_ground_truth

    raw = ROOT / "data" / "datasets" / "caviar" / "raw"
    features, sequences, labels, clips = [], [], [], []
    for name, xml in CLIPS.items():
        if (name in TEST_CLIPS) != (split == "test") or not (raw / xml).exists():
            continue
        clips.append(name)
        for track in gt_tracks(parse_ground_truth(raw / xml)).values():
            track = track[::2]  # 25 FPS -> 12.5 FPS, close to the 10 FPS runtime
            points = [(t, x, y, h) for t, x, y, h, _ in track]
            for feature, sequence, label in sliding_windows(points, frame_labels(track)):
                features.append(feature)
                sequences.append(sequence)
                labels.append(CLASS_INDEX[label])
    return _stack(features, sequences, labels), clips


def _stack(features, sequences, labels):
    if not features:
        return None
    return (np.stack(features).astype(np.float32), np.stack(sequences).astype(np.float32),
            np.asarray(labels, dtype=np.int64))


def _merge(*parts):
    parts = [part for part in parts if part is not None]
    return tuple(np.concatenate([part[index] for part in parts]) for index in range(3))


def _scores(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "f1_per_class": {name: round(float(value), 4) for name, value in zip(
            CLASSES, f1_score(y_true, y_pred, average=None, labels=list(range(len(CLASSES)))))},
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist(),
    }


def train_gbm(train, evaluations: dict, out: Path) -> dict:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    started = time.time()
    model = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1e-3,
        class_weight="balanced", early_stopping=True, validation_fraction=0.1, random_state=42,
    )
    model.fit(train[0], np.asarray(CLASSES)[train[2]])
    metrics = {name: _scores(data[2], np.asarray([CLASS_INDEX[c] for c in model.predict(data[0])]))
               for name, data in evaluations.items() if data is not None}
    payload = {"kind": "gbm", "name": "hist-gbm", "model": model, "classes": CLASSES,
               "feature_names": FEATURE_NAMES, "window_seconds": WINDOW_SECONDS, "metrics": metrics}
    joblib.dump(payload, out)
    return {"path": str(out), "seconds": round(time.time() - started, 1), "metrics": metrics}


def train_gru(train, validation, evaluations: dict, out: Path, args) -> dict:
    import torch
    from torch import nn

    from services.trajectory_classifier import build_gru

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    started = time.time()
    mean = train[0].mean(axis=0)
    std = train[0].std(axis=0) + 1e-6
    config = {"hidden": args.hidden, "layers": 2, "dropout": 0.2}
    model = build_gru(**config).to(device)
    counts = np.bincount(train[2], minlength=len(CLASSES)).astype(np.float32)
    weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    def tensors(data):
        return (torch.from_numpy(data[1]).to(device),
                torch.from_numpy(((data[0] - mean) / std).astype(np.float32)).to(device),
                torch.from_numpy(data[2]).to(device))

    train_t, val_t = tensors(train), tensors(validation)
    best_loss, best_state, patience = float("inf"), None, 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(train_t[2]), device=device)
        total = 0.0
        for start in range(0, len(order), args.batch):
            index = order[start:start + args.batch]
            optimizer.zero_grad()
            loss = loss_fn(model(train_t[0][index], train_t[1][index]), train_t[2][index])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(index)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_t[0], val_t[1]), val_t[2]))
        history.append({"epoch": epoch + 1, "train_loss": round(total / len(order), 4),
                        "val_loss": round(val_loss, 4)})
        print(f"  GRU epoch {epoch + 1:3d}  train {total / len(order):.4f}  val {val_loss:.4f}")
        if val_loss < best_loss - 1e-4:
            best_loss, patience = val_loss, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    metrics = {}
    for name, data in evaluations.items():
        if data is None:
            continue
        seq, feat, _ = tensors(data)
        with torch.no_grad():
            predicted = torch.cat([
                model(seq[i:i + 4096], feat[i:i + 4096]).argmax(dim=1) for i in range(0, len(seq), 4096)
            ]).cpu().numpy()
        metrics[name] = _scores(data[2], predicted)
    torch.save({"kind": "gru", "name": "gru-fused", "state_dict": best_state, "config": config,
                "feature_mean": mean.tolist(), "feature_std": std.tolist(), "classes": CLASSES,
                "window_seconds": WINDOW_SECONDS, "metrics": metrics, "history": history}, out)
    return {"path": str(out), "device": device, "epochs_run": len(history),
            "seconds": round(time.time() - started, 1), "metrics": metrics}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenarios", type=int, default=150, help="synthetic training scenarios")
    parser.add_argument("--val-scenarios", type=int, default=40)
    parser.add_argument("--no-caviar", action="store_true")
    parser.add_argument("--skip-gru", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(ROOT / "models"))
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Génération des fenêtres synthétiques ({args.scenarios} + {args.val_scenarios} scénarios)...")
    synthetic_train = synthetic_windows(TRAIN_SEED, args.scenarios)
    synthetic_val = synthetic_windows(VAL_SEED, args.val_scenarios)
    caviar_train = caviar_test = None
    caviar_clips = {"train": [], "test": []}
    if not args.no_caviar:
        caviar_train, caviar_clips["train"] = caviar_windows("train")
        caviar_test, caviar_clips["test"] = caviar_windows("test")
    train = _merge(synthetic_train, caviar_train)
    print(f"Fenêtres: train={len(train[2])} (CAVIAR {0 if caviar_train is None else len(caviar_train[2])}), "
          f"val synth={len(synthetic_val[2])}, test CAVIAR={0 if caviar_test is None else len(caviar_test[2])}")
    print("Répartition train:", dict(zip(CLASSES, np.bincount(train[2], minlength=len(CLASSES)).tolist())))
    evaluations = {"synthetic_val": synthetic_val, "caviar_test": caviar_test}

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "classes": CLASSES,
        "features": FEATURE_NAMES,
        "window_seconds": WINDOW_SECONDS,
        "data": {"synthetic_train_scenarios": args.scenarios, "synthetic_val_scenarios": args.val_scenarios,
                 "caviar_clips": caviar_clips, "train_windows": int(len(train[2]))},
    }
    print("Entraînement GBM...")
    report["gbm"] = train_gbm(train, evaluations, out / "trajectory_gbm.joblib")
    print(json.dumps(report["gbm"]["metrics"], indent=1))
    if not args.skip_gru:
        print("Entraînement GRU...")
        report["gru"] = train_gru(train, synthetic_val, evaluations, out / "trajectory_gru.pt", args)
        print(json.dumps(report["gru"]["metrics"], indent=1))

    bench = ROOT / "data" / "benchmarks"
    bench.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (bench / f"trajectory-training-{stamp}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["| modèle | jeu | n | accuracy | macro F1 | F1 passerby | F1 waiting |", "|---|---|---|---|---|---|---|"]
    for model_name in ("gbm", "gru"):
        for split, scores in report.get(model_name, {}).get("metrics", {}).items():
            lines.append(f"| {model_name} | {split} | {scores['n']} | {scores['accuracy']} | {scores['macro_f1']} | "
                         f"{scores['f1_per_class']['passerby']} | {scores['f1_per_class']['waiting']} |")
    (bench / f"trajectory-training-{stamp}.md").write_text(
        "# Classifieur de trajectoires\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    exit_code = main()
    # On Windows, PyTorch (CUDA) and scikit-learn each load an OpenMP runtime; their
    # teardown can crash the interpreter AFTER everything is saved (0xC0000409).
    # Leave immediately once the work is done so the exit code reflects the result.
    sys.stdout.flush()
    sys.stderr.flush()
    import os

    os._exit(exit_code)
