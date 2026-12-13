"""Stable output formats shared by the experiment stages."""
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

CLASSES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")
LABELS = np.arange(len(CLASSES))
SEED = 42
FOLDS = 5
DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    draft = path.with_name(path.name + ".part")
    draft.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    draft.replace(path)


def write_rows(path, fields, rows):
    draft = path.with_name(path.name + ".part")
    with draft.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draft.replace(path)


def append_row(path, row):
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
        if needs_header:
            writer.writeheader()
        writer.writerow(row)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metrics(targets, predictions):
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=LABELS, average="macro", zero_division=0)),
    }


def class_scores(estimator, features):
    if hasattr(estimator, "predict_proba"):
        return "probability", estimator.predict_proba(features)
    return "ovr_decision", estimator.decision_function(features)


def environment():
    packages = {}
    for package in ("numpy", "scipy", "scikit-learn", "scikit-image", "Pillow", "torch", "torchvision", "tensorboard"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = os.environ.get("FLOWERS_CODE_COMMIT")
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "packages": packages,
        "code_commit": commit,
        "source_sha256": {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
    }


def normalized_relative(path):
    path = Path(path)
    if not path.parts or path.is_absolute() or ".." in path.parts or path.drive:
        raise ValueError("Expected a project-relative image path")
    return path.as_posix()


def fail(message):
    print(message, file=sys.stderr)
    return 2
