"""Phase 4: train and compare the forecasting models on the simulated restaurant.

Tasks (ROADMAP.md, phase 4 + the wait model needed by phase 5):

=====================  ==========================================  =====================
task                   target                                      baseline
=====================  ==========================================  =====================
arrivals               people arriving in the next 15 min          mean per weekday-type/slot
remaining_dining       seconds until the table is left             median per elapsed bin/size
remaining_ready        seconds until the table is ready again      median per elapsed bin/size
cleaning               cleaning duration (departure -> ready)      historical median
wait_to_seat           queue wait of a party that gets seated      median per hour
=====================  ==========================================  =====================

Whole days are split chronologically by the simulator (train / validation / test). The
model is chosen on validation only when it beats the baseline there, then measured once
on test. Results are SYNTHETIC: they validate the pipeline, not a real restaurant.

    uv run python scripts/train_forecasting.py            # 180 simulated days, seed 42
    uv run python scripts/train_forecasting.py --days 365 --seed 7

Outputs: models/forecast_<task>.joblib, data/benchmarks/forecasting-*.{json,md}
and data/benchmarks/forecasting-latest.json (shown on the dashboard).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "data" / "benchmarks"
MODELS = ROOT / "models"


# ---------------------------------------------------------------------- data
def ensure_dataset(days: int, seed: int) -> Path:
    path = ROOT / "data" / "simulation" / f"forecast-{days}d-seed{seed}"
    if not (path / "manifest.json").exists():
        print(f"Génération de {days} jours simulés -> {path}", flush=True)
        subprocess.run([sys.executable, "-m", "src.simulation", "--days", str(days), "--seed", str(seed),
                        "--output", str(path)], cwd=ROOT, check=True)
    return path


def load(path: Path) -> dict:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    arrivals_file = next(name for name in manifest["files"] if name.startswith("arrivals_"))
    tables = {
        "arrivals": pd.read_csv(path / arrivals_file),
        "snapshots": pd.read_csv(path / "duration_snapshots.csv"),
        "visits": pd.read_csv(path / "visits.csv", parse_dates=["seated_at", "departed_at", "ready_at"]),
        "parties": pd.read_csv(path / "parties.csv", parse_dates=["arrived_at"]),
    }
    return {"manifest": manifest, **tables}


def split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {name: frame[frame["split"] == name].copy() for name in ("train", "validation", "test")}


# ---------------------------------------------------------------------- models
def candidates(categorical: list[str], numeric: list[str], poisson: bool) -> dict:
    ridge = make_pipeline(
        ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ]),
        Ridge(alpha=1.0),
    )
    forest = make_pipeline(
        ColumnTransformer([("all", SimpleImputer(strategy="median"), categorical + numeric)]),
        RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42),
    )
    boosting = HistGradientBoostingRegressor(
        loss="poisson" if poisson else "absolute_error", max_iter=500, learning_rate=0.05,
        early_stopping=True, validation_fraction=0.1, random_state=42,
    )
    return {"ridge": ridge, "random_forest": forest, "hist_gradient_boosting": boosting}


def scores(y_true, y_pred, scale: float = 1.0) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)) / scale, 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))) / scale, 3),
        "n": int(len(y_true)),
    }


def run_task(name: str, data: dict[str, pd.DataFrame], features: list[str], categorical: list[str],
             target: str, baseline_keys: list[str], unit: str, scale: float, poisson: bool = False,
             extra_eval=None, max_train_rows: int = 60000) -> dict:
    """Fit baseline + candidates on train, pick on validation, report on test."""
    started = time.time()
    train, val, test = (data[k].dropna(subset=[target]) for k in ("train", "validation", "test"))
    if len(train) > max_train_rows:
        train = train.sample(max_train_rows, random_state=42)
    numeric = [column for column in features if column not in categorical]

    # baseline: grouped mean (counts) or median (durations) learnt on train only
    statistic = "mean" if poisson else "median"
    table = train.groupby(baseline_keys)[target].agg(statistic) if baseline_keys else None
    fallback = float(train[target].agg(statistic))

    def baseline_predict(frame):
        if table is None:
            return np.full(len(frame), fallback)
        keys = frame[baseline_keys].apply(tuple, axis=1) if len(baseline_keys) > 1 else frame[baseline_keys[0]]
        return keys.map(table).fillna(fallback).to_numpy()

    results = {"baseline": {"validation": scores(val[target], baseline_predict(val), scale),
                            "test": scores(test[target], baseline_predict(test), scale)}}
    fitted = {}
    for model_name, model in candidates(categorical, numeric, poisson).items():
        model.fit(train[features], train[target])
        fitted[model_name] = model
        results[model_name] = {"validation": scores(val[target], model.predict(val[features]), scale),
                               "test": scores(test[target], model.predict(test[features]), scale)}
        print(f"  [{name}] {model_name:<24} val MAE {results[model_name]['validation']['mae']:.3f} {unit}", flush=True)

    best_model = min(fitted, key=lambda key: results[key]["validation"]["mae"])
    beats_baseline = results[best_model]["validation"]["mae"] < results["baseline"]["validation"]["mae"]
    chosen = best_model if beats_baseline else "baseline"
    report = {
        "task": name, "target": target, "unit": unit, "features": features,
        "train_rows": int(len(train)), "results": results, "chosen": chosen,
        "baseline_test_mae": results["baseline"]["test"]["mae"],
        "chosen_test_mae": results[chosen]["test"]["mae"],
        "gain_vs_baseline_pct": round(100 * (1 - results[chosen]["test"]["mae"]
                                             / max(results["baseline"]["test"]["mae"], 1e-9)), 1),
        "seconds": round(time.time() - started, 1),
    }
    if extra_eval is not None:
        chosen_predict = baseline_predict if chosen == "baseline" else fitted[chosen].predict
        report["extra"] = extra_eval(test, chosen_predict, baseline_predict)
    payload = {"task": name, "kind": chosen, "features": features, "target": target, "unit": unit,
               "model": None if chosen == "baseline" else fitted[chosen],
               "baseline": {"keys": baseline_keys, "statistic": statistic,
                            "table": None if table is None else table.to_dict(), "fallback": fallback},
               "metrics": report}
    joblib.dump(payload, MODELS / f"forecast_{name}.joblib")
    return report


# ---------------------------------------------------------------------- tasks
def peak_eval(target: str):
    def evaluate(test, chosen_predict, baseline_predict):
        peak = test[(test["hour"] >= 12) & (test["hour"] < 14)].dropna(subset=[target])
        return {"peak_12h_14h": {"n": int(len(peak)),
                                 "baseline_mae": round(float(mean_absolute_error(peak[target], baseline_predict(peak))), 3),
                                 "chosen_mae": round(float(mean_absolute_error(peak[target], chosen_predict(peak))), 3)}}
    return evaluate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    MODELS.mkdir(parents=True, exist_ok=True)
    BENCH.mkdir(parents=True, exist_ok=True)

    path = ensure_dataset(args.days, args.seed)
    data = load(path)
    manifest = data["manifest"]
    reports = []

    # 1. arrivals per 15 min (count target -> Poisson boosting)
    arrivals = data["arrivals"].copy()
    arrivals["weekend"] = (arrivals["weekday"] >= 5).astype(int)
    arrival_features = manifest["features"]["arrivals"] + ["weekend"]
    print("1. Arrivées par 15 min", flush=True)
    reports.append(run_task("arrivals", split(arrivals), arrival_features, ["weekday", "hour"],
                            "target_arriving_people", ["weekend", "hour", "minute"], "personnes", 1.0,
                            poisson=True, extra_eval=peak_eval("target_arriving_people")))

    # 2-3. remaining time at a table (duration snapshots)
    snapshots = data["snapshots"].copy()
    snapshots["elapsed_bin"] = (snapshots["elapsed_seated_seconds"] // 300).astype(int)
    duration_features = manifest["features"]["remaining_duration"]
    print("2. Temps restant avant départ", flush=True)
    reports.append(run_task("remaining_dining", split(snapshots), duration_features, ["weekday"],
                            "target_remaining_dining_seconds", ["elapsed_bin", "party_size"], "min", 60.0))
    print("3. Temps restant avant table prête (nettoyage inclus)", flush=True)
    reports.append(run_task("remaining_ready", split(snapshots), duration_features, ["weekday"],
                            "target_remaining_ready_seconds", ["elapsed_bin", "party_size"], "min", 60.0))

    # 4. cleaning duration
    visits = data["visits"].dropna(subset=["departed_at", "ready_at"]).copy()
    visits["cleaning_seconds"] = (visits["ready_at"] - visits["departed_at"]).dt.total_seconds()
    visits["hour"] = visits["departed_at"].dt.hour
    visits["weekday"] = visits["departed_at"].dt.day_of_week
    print("4. Durée du nettoyage", flush=True)
    reports.append(run_task("cleaning", split(visits), ["party_size", "capacity", "hour", "weekday"], ["weekday"],
                            "cleaning_seconds", [], "min", 60.0))

    # 5. wait before being seated, with the queue state at the arrival's 15-min bucket
    parties = data["parties"][data["parties"]["outcome"] == "seated"].copy()
    buckets = data["arrivals"][["run_id", "bucket_start", "queue_people_start", "occupied_tables_start",
                                "ready_tables_start"]].copy()
    buckets["bucket_start"] = pd.to_datetime(buckets["bucket_start"])
    parties["bucket_start"] = parties["arrived_at"].dt.floor("15min")
    parties = parties.merge(buckets, on=["run_id", "bucket_start"], how="left")
    parties["hour"] = parties["arrived_at"].dt.hour
    parties["minute"] = parties["arrived_at"].dt.minute
    parties["weekday"] = parties["arrived_at"].dt.day_of_week
    wait_features = ["party_size", "hour", "minute", "weekday", "queue_people_start",
                     "occupied_tables_start", "ready_tables_start"]
    print("5. Attente avant d'être placé (groupes placés)", flush=True)
    reports.append(run_task("wait_to_seat", split(parties), wait_features, ["weekday"],
                            "target_wait_to_seat_seconds", ["hour"], "min", 60.0))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    payload = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": str(path),
               "dataset_id": manifest["dataset_id"], "days": args.days, "seed": args.seed,
               "split_days": manifest["split_days"], "synthetic": True, "tasks": reports}
    (BENCH / f"forecasting-{stamp}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (BENCH / "forecasting-latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    labels = {"arrivals": "Arrivées / 15 min", "remaining_dining": "Temps restant à table",
              "remaining_ready": "Temps avant table prête", "cleaning": "Durée du nettoyage",
              "wait_to_seat": "Attente avant placement"}
    lines = [f"# Prévisions (phase 4) — données SIMULÉES, {args.days} jours, seed {args.seed}", "",
             f"Jours: {manifest['split_days']}. Modèle retenu sur la validation, mesuré une fois sur le test.", "",
             "| tâche | unité | référence (MAE test) | modèle retenu | MAE test | gain |", "|---|---|---|---|---|---|"]
    for report in reports:
        lines.append(f"| {labels[report['task']]} | {report['unit']} | {report['baseline_test_mae']} | "
                     f"{report['chosen']} | {report['chosen_test_mae']} | {report['gain_vs_baseline_pct']} % |")
    peak = reports[0].get("extra", {}).get("peak_12h_14h")
    if peak:
        lines += ["", f"Rush 12h-14h (arrivées): référence {peak['baseline_mae']} vs modèle {peak['chosen_mae']} personnes / 15 min."]
    (BENCH / f"forecasting-{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    import os

    os._exit(exit_code)
