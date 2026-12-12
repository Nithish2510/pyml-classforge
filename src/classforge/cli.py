"""Command-line interface for ClassForge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import BinaryLogisticModel, evaluate, fit, read_features_csv, read_labeled_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="classforge", description="Train and inspect an explainable binary classifier.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit a model from a labeled CSV")
    train.add_argument("csv")
    train.add_argument("--target", required=True)
    train.add_argument("--model", default="classforge-model.json")
    train.add_argument("--epochs", type=int, default=1200)
    train.add_argument("--learning-rate", type=float, default=0.08)
    train.add_argument("--l2", type=float, default=0.01)
    score = commands.add_parser("evaluate", help="evaluate a saved model on labeled rows")
    score.add_argument("model")
    score.add_argument("csv")
    score.add_argument("--target", required=True)
    predict = commands.add_parser("predict", help="predict labels for an unlabeled CSV")
    predict.add_argument("model")
    predict.add_argument("csv")
    predict.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            rows, labels, names = read_labeled_csv(args.csv, args.target)
            model = fit(rows, labels, names, epochs=args.epochs,
                        learning_rate=args.learning_rate, l2=args.l2)
            Path(args.model).write_text(model.to_json(), encoding="utf-8")
            print(json.dumps({"model": args.model, "rows": len(rows),
                              "features": list(names), "classes": model.classes}, indent=2))
        elif args.command == "evaluate":
            model = BinaryLogisticModel.from_json(Path(args.model).read_text(encoding="utf-8"))
            rows, labels, _ = read_labeled_csv(args.csv, args.target, model.feature_names)
            print(json.dumps(evaluate(model, rows, labels), indent=2))
        else:
            model = BinaryLogisticModel.from_json(Path(args.model).read_text(encoding="utf-8"))
            rows = read_features_csv(args.csv, model.feature_names)
            print(json.dumps([{"row": i + 1, "prediction": model.predict(row),
                               "positive_probability": round(model.probability(row), 6)}
                              for i, row in enumerate(rows)], indent=2))
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"classforge: error: {exc}\n")
