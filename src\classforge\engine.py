"""Binary logistic regression with transparent preprocessing and metrics."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class BinaryLogisticModel:
    feature_names: tuple[str, ...]
    classes: tuple[str, str]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float

    def probability(self, row: Sequence[float]) -> float:
        if len(row) != len(self.feature_names):
            raise ValueError("feature count does not match the trained model")
        if any(not math.isfinite(float(value)) for value in row):
            raise ValueError("features must be finite numbers")
        z = self.intercept + sum(
            weight * ((float(value) - mean) / scale)
            for value, mean, scale, weight in zip(row, self.means, self.scales,
                                                   self.weights, strict=True)
        )
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-min(z, 709.0)))
        exp_z = math.exp(max(z, -709.0))
        return exp_z / (1.0 + exp_z)

    def predict(self, row: Sequence[float], threshold: float = 0.5) -> str:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        return self.classes[int(self.probability(row) >= threshold)]

    def to_json(self) -> str:
        return json.dumps({"format": "classforge-model-v1", **asdict(self)}, indent=2)

    @classmethod
    def from_json(cls, content: str) -> "BinaryLogisticModel":
        data = json.loads(content)
        if data.pop("format", None) != "classforge-model-v1":
            raise ValueError("unsupported ClassForge model format")
        data["feature_names"] = tuple(data["feature_names"])
        data["classes"] = tuple(data["classes"])
        for key in ("means", "scales", "weights"):
            data[key] = tuple(float(value) for value in data[key])
        if len(data["classes"]) != 2 or len(data["feature_names"]) != len(data["weights"]):
            raise ValueError("invalid model dimensions")
        return cls(**data)


def read_labeled_csv(path: str | Path, target: str,
                     feature_names: Sequence[str] | None = None) -> tuple[list[list[float]], list[str], tuple[str, ...]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or target not in reader.fieldnames:
            raise ValueError(f"target column {target!r} is missing")
        features = tuple(feature_names) if feature_names is not None else tuple(
            name for name in reader.fieldnames if name != target
        )
        missing = set(features) - set(reader.fieldnames)
        if target in features or missing:
            invalid = missing | ({target} if target in features else set())
            raise ValueError(f"invalid feature columns: {', '.join(sorted(invalid))}")
        if not features:
            raise ValueError("at least one numeric feature column is required")
        rows, labels = [], []
        for line, record in enumerate(reader, start=2):
            try:
                rows.append([float(record[name]) for name in features])
                label = record[target]
                if label is None or not label.strip():
                    raise ValueError("empty target")
                labels.append(label.strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid value on CSV line {line}: {exc}") from exc
    if len(set(labels)) != 2:
        raise ValueError("binary classification needs exactly two target classes")
    if not rows:
        raise ValueError("CSV has no data rows")
    return rows, labels, features


def read_features_csv(path: str | Path, feature_names: Sequence[str]) -> list[list[float]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(feature_names) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing feature columns: {', '.join(sorted(missing))}")
        rows = []
        for line, record in enumerate(reader, start=2):
            try:
                values = [float(record[name]) for name in feature_names]
                if any(not math.isfinite(value) for value in values):
                    raise ValueError("features must be finite")
                rows.append(values)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid feature on CSV line {line}: {exc}") from exc
    return rows


def fit(rows: Sequence[Sequence[float]], labels: Sequence[str], feature_names: Sequence[str], *,
        epochs: int = 1200, learning_rate: float = 0.08, l2: float = 0.01,
        tolerance: float = 1e-9) -> BinaryLogisticModel:
    if len(rows) != len(labels) or not rows:
        raise ValueError("rows and labels must have the same nonzero length")
    if len(set(labels)) != 2:
        raise ValueError("binary classification needs exactly two classes")
    if len(feature_names) == 0 or any(len(row) != len(feature_names) for row in rows):
        raise ValueError("each row must match the nonzero feature count")
    if epochs < 1 or learning_rate <= 0 or l2 < 0 or tolerance < 0:
        raise ValueError("epochs, learning_rate, l2, or tolerance is invalid")
    values = [[float(x) for x in row] for row in rows]
    if any(not math.isfinite(x) for row in values for x in row):
        raise ValueError("features must be finite numbers")
    classes = tuple(sorted(set(labels)))
    y = [float(label == classes[1]) for label in labels]
    n, width = len(values), len(feature_names)
    means = [sum(row[j] for row in values) / n for j in range(width)]
    scales = [math.sqrt(sum((row[j] - means[j]) ** 2 for row in values) / n)
              for j in range(width)]
    scales = [scale if scale > 1e-12 else 1.0 for scale in scales]
    x = [[(row[j] - means[j]) / scales[j] for j in range(width)] for row in values]
    weights, intercept, previous_loss = [0.0] * width, 0.0, float("inf")
    for _ in range(epochs):
        grad_w, grad_b, loss = [0.0] * width, 0.0, 0.0
        for vector, target in zip(x, y, strict=True):
            z = intercept + sum(w * v for w, v in zip(weights, vector, strict=True))
            probability = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
            loss += -(target * math.log(max(probability, 1e-15))
                      + (1 - target) * math.log(max(1 - probability, 1e-15)))
            error = probability - target
            grad_b += error
            for j, value in enumerate(vector):
                grad_w[j] += error * value
        loss = loss / n + 0.5 * l2 * sum(weight * weight for weight in weights)
        grad_w = [grad_w[j] / n + l2 * weights[j] for j in range(width)]
        grad_b /= n
        weights = [weights[j] - learning_rate * grad_w[j] for j in range(width)]
        intercept -= learning_rate * grad_b
        if abs(previous_loss - loss) < tolerance:
            break
        previous_loss = loss
    return BinaryLogisticModel(tuple(feature_names), classes, tuple(means), tuple(scales),
                               tuple(weights), intercept)


def evaluate(model: BinaryLogisticModel, rows: Iterable[Sequence[float]],
             labels: Sequence[str], threshold: float = 0.5) -> dict[str, float | int]:
    predictions = [model.predict(row, threshold) for row in rows]
    if len(predictions) != len(labels) or not labels:
        raise ValueError("predictions and labels must have the same nonzero length")
    positive = model.classes[1]
    tp = sum(p == positive and y == positive for p, y in zip(predictions, labels, strict=True))
    fp = sum(p == positive and y != positive for p, y in zip(predictions, labels, strict=True))
    fn = sum(p != positive and y == positive for p, y in zip(predictions, labels, strict=True))
    accuracy = sum(p == y for p, y in zip(predictions, labels, strict=True)) / len(labels)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"rows": len(labels), "accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1, "true_positive": tp, "false_positive": fp,
            "false_negative": fn}
