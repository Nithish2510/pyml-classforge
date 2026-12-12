# ClassForge

An explainable binary tabular classifier built in Python. It reads a labeled CSV, standardizes numeric features, fits logistic regression with batch gradient descent and optional L2 regularization, saves a portable JSON model, and supports evaluation and prediction.

## Why it exists

ClassForge is a compact end-to-end ML project for learning the path from raw rows to a saved model and measurable predictions. The implementation keeps preprocessing and model parameters visible instead of hiding them behind a framework.

## Features

- Binary logistic regression and configurable classification threshold.
- Standard scaling learned from training rows and stored with the model.
- Optional L2 penalty and deterministic training.
- Accuracy, precision, recall, F1, and confusion counts.
- Train, evaluate, and predict CLI commands with JSON output.
- Standard-library runtime; no third-party packages required.

## Install and run

Python 3.11 or newer is required.

```console
python -m pip install .
classforge train examples/churn.csv --target churn --model churn.json
classforge evaluate churn.json examples/churn.csv --target churn
```

For an unlabeled CSV, include the same feature columns (their order is read from the model):

```console
classforge predict churn.json examples/new_customers.csv
```

To run from a checkout without installing:

```console
python -m classforge train examples/churn.csv --target churn
```

## Model and metrics

Labels are sorted lexically; the second label is treated as the positive class. The default prediction threshold is 0.5. For imbalanced data, inspect precision and recall and choose a threshold based on the actual cost of false positives and false negatives. Use a separate holdout dataset for honest evaluation; the included sample is for demonstration only.

## Repository map

```text
src/classforge/   model, CSV utilities, and CLI
tests/            standard-library unit tests
examples/         small labeled example
docs/             design notes and known limits
```

```console
python -m unittest discover -s tests -v
```

See [design](docs/design.md) and [known limits](docs/limits.md). This project is an educational baseline, not a claim of production readiness.
