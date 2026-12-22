"""Online passerby / waiting classifier for entrance tracks.

Two interchangeable backends trained by ``scripts/train_trajectory_model.py``:

* ``gbm`` — scikit-learn HistGradientBoosting on the hand-crafted window features.
* ``gru`` — a small PyTorch GRU on the 10 Hz motion sequence fused with the same
  features (trained on the RTX GPU, runs on CPU or GPU at inference).

Both expose ``predict_batch(list_of_points) -> list[dict | None]`` so the entrance
processor stays backend-agnostic. ``None`` means "not enough history yet".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from services.trajectory import (
    CLASSES,
    FEATURE_NAMES,
    SEQUENCE_CHANNELS,
    WINDOW_SECONDS,
    window_features,
    window_sequence,
)


def build_gru(hidden: int = 64, layers: int = 2, dropout: float = 0.2):
    import torch
    from torch import nn

    class TrajectoryGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(
                input_size=len(SEQUENCE_CHANNELS),
                hidden_size=hidden,
                num_layers=layers,
                batch_first=True,
                dropout=dropout if layers > 1 else 0.0,
            )
            self.features = nn.Sequential(
                nn.Linear(len(FEATURE_NAMES), hidden), nn.ReLU(), nn.Dropout(dropout)
            )
            self.head = nn.Sequential(
                nn.Linear(hidden * 2, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, len(CLASSES)),
            )

        def forward(self, sequence, features):
            _, state = self.gru(sequence)
            fused = torch.cat([state[-1], self.features(features)], dim=1)
            return self.head(fused)

    return TrajectoryGRU()


class TrajectoryClassifier:
    """Backend-agnostic wrapper; load with :func:`load_trajectory_classifier`."""

    def __init__(self, kind: str, payload: dict, device: str = "cpu"):
        self.kind = kind
        self.payload = payload
        self.classes = tuple(payload.get("classes", CLASSES))
        self.window_seconds = float(payload.get("window_seconds", WINDOW_SECONDS))
        self.device = device
        self.name = f"{kind}:{payload.get('name', 'trajectory')}"
        if kind == "gru":
            import torch

            config = payload.get("config", {})
            self.model = build_gru(
                hidden=int(config.get("hidden", 64)),
                layers=int(config.get("layers", 2)),
                dropout=float(config.get("dropout", 0.2)),
            )
            self.model.load_state_dict(payload["state_dict"])
            self.model.to(device).eval()
            self.feature_mean = np.asarray(payload["feature_mean"], dtype=np.float32)
            self.feature_std = np.asarray(payload["feature_std"], dtype=np.float32)
            self._torch = torch
        else:
            self.model = payload["model"]

    def predict_proba(self, points) -> dict | None:
        return self.predict_batch([points])[0]

    def predict_batch(self, trajectories) -> list[dict | None]:
        results: list[dict | None] = [None] * len(trajectories)
        features, sequences, indices = [], [], []
        for index, points in enumerate(trajectories):
            vector = window_features(points, self.window_seconds)
            if vector is None:
                continue
            if self.kind == "gru":
                sequence = window_sequence(points, self.window_seconds)
                if sequence is None:
                    continue
                sequences.append(sequence)
            features.append(vector)
            indices.append(index)
        if not indices:
            return results
        feature_array = np.stack(features)
        if self.kind == "gru":
            torch = self._torch
            normalized = (feature_array - self.feature_mean) / self.feature_std
            with torch.inference_mode():
                logits = self.model(
                    torch.from_numpy(np.stack(sequences)).to(self.device),
                    torch.from_numpy(normalized.astype(np.float32)).to(self.device),
                )
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        else:
            probabilities = self.model.predict_proba(feature_array)
            model_classes = [str(item) for item in getattr(self.model, "classes_", self.classes)]
            if model_classes != list(self.classes):
                reordered = np.zeros((len(feature_array), len(self.classes)))
                for column, name in enumerate(model_classes):
                    if name in self.classes:
                        reordered[:, self.classes.index(name)] = probabilities[:, column]
                probabilities = reordered
        for row, index in enumerate(indices):
            results[index] = {
                name: float(probabilities[row, column])
                for column, name in enumerate(self.classes)
            }
        return results


def load_trajectory_classifier(path: str | Path | None, device: str | None = None):
    """Load a trained classifier, or return ``None`` when no path is configured."""
    if not path:
        return None
    path = Path(path)
    if not path.is_absolute():
        from config import PROJECT_ROOT

        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Trajectory model not found: {path}")
    if path.suffix == ".pt":
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return TrajectoryClassifier("gru", payload, device=device)
    import joblib

    payload = joblib.load(path)
    return TrajectoryClassifier("gbm", payload)
