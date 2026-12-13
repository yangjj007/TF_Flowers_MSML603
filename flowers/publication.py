"""Validate, archive, and export the completed experiment."""
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from .common import CLASSES, FOLDS, metrics, read_json, read_rows, sha256, write_json, write_rows
from .evaluation import fold_summary

SUMMARY_FIELDS = (
    "experiment", "model", "features", "selected_configuration",
    "cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "cv_accuracy_sd", "test_macro_f1", "test_accuracy",
    "fit_seconds", "predict_seconds", "development_feature_seconds", "test_feature_seconds", "device",
)
EXPECTED = (
    "majority", "logistic_hsv", "rbf_svm_hsv", "random_forest_hsv",
    "logistic_hsv_hog", "rbf_svm_hsv_hog", "random_forest_hsv_hog", "resnet18",
)
TEXT_SUFFIXES = {".csv", ".json"}
BINARY_SUFFIXES = {".pt", ".joblib"}
PREFIX = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")
CREDENTIAL = re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
LOCAL_PATH = re.compile(rb'(?:[A-Za-z]:[\\/]{1,2}(?:Users|Python Project|Windows)[\\/]|/(?:inspire|workspace|home|root)/)')


def get_run(results, run_id):
    if not PREFIX.fullmatch(run_id):
        raise ValueError("Run IDs must be short names made of letters, digits, dots, underscores, or hyphens")
    return results / run_id


def evaluation_paths(run, experiment):
    return run / "resnet" if experiment == "resnet18" else run / "classic" / experiment


def cross_check(run):
    dataset = read_json(run / "dataset.json")
    if sha256(run / "manifest.csv") != dataset["manifest_sha256"]:
        raise ValueError("The shared manifest changed after the split was created")
    manifest = read_rows(run / "manifest.csv")
    expected_by_split = {
        "validation": {row["sample_id"]: row for row in manifest if row["split"] == "development"},
        "test": {row["sample_id"]: row for row in manifest if row["split"] == "test"},
    }
    summary = read_rows(run / "classic" / "summary.csv") + read_rows(run / "resnet" / "summary.csv")
    if sorted(row["experiment"] for row in summary) != sorted(EXPECTED):
        raise ValueError("Expected exactly the seven classical results and one ResNet result")

    for experiment_row in summary:
        experiment = experiment_row["experiment"]
        directory = evaluation_paths(run, experiment)
        prediction_rows = read_rows(directory / "predictions.csv")
        for split, expected in expected_by_split.items():
            predictions = [row for row in prediction_rows if row["split"] == split]
            if len(predictions) != len(expected) or {row["sample_id"] for row in predictions} != set(expected):
                raise ValueError(f"{experiment} has incorrect or missing {split} prediction rows")
            for row in predictions:
                if any(row[key] != expected[row["sample_id"]][manifest_key]
                       for key, manifest_key in (("path", "path"), ("true_label", "label"), ("fold", "fold"))):
                    raise ValueError(f"{experiment} predictions disagree with the split manifest")
                scores = [float(row[f"score_{name}"]) for name in CLASSES]
                if not np.all(np.isfinite(scores)):
                    raise ValueError(f"{experiment} has an invalid class score")
            if split == "test":
                fields = {f"test_{name}": value for name, value in prediction_metrics(predictions).items()}
            else:
                fold_metrics = [prediction_metrics([row for row in predictions if int(row["fold"]) == fold])
                                for fold in range(1, FOLDS + 1)]
                fields = {f"cv_{name}": value for name, value in fold_summary(fold_metrics).items()}
            for key, expected_value in fields.items():
                if not np.isclose(float(experiment_row[key]), expected_value, atol=1e-10, rtol=0):
                    raise ValueError(f"{experiment} {key} does not match saved predictions")

    has_smoke = any(read_json(run / stage / "config.json")["mode"] != "standard" for stage in ("classic", "resnet"))
    return summary, has_smoke


def prediction_metrics(rows):
    return metrics([CLASSES.index(row["true_label"]) for row in rows],
                   [CLASSES.index(row["predicted_label"]) for row in rows])


def distributable(run):
    for path in sorted(run.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        is_event = re.fullmatch(r"events\.out\.tfevents\.flowers\.[0-9]+", path.name)
        if path.suffix not in TEXT_SUFFIXES | BINARY_SUFFIXES and not is_event:
            continue
        if path.suffix in TEXT_SUFFIXES:
            content = path.read_bytes()
            if CREDENTIAL.search(content) or LOCAL_PATH.search(content):
                raise ValueError(f"Public artifact contains sensitive text: {path.relative_to(run).as_posix()}")
        yield path


def package(run, results, publish):
    summary, is_smoke = cross_check(run)
    if publish and is_smoke:
        raise ValueError("Smoke-run results cannot be exported as formal experiment results")
    write_rows(run / "summary.csv", SUMMARY_FIELDS, summary)

    manifest = run / "artifact_manifest.json"
    if manifest.exists():
        manifest.unlink()
    files = list(distributable(run))
    checksums = {path.relative_to(run).as_posix(): sha256(path) for path in files}
    write_json(manifest, {"run_id": run.name, "mode": "smoke" if is_smoke else "standard", "sha256": checksums})

    archive_dir = results / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / f"TF_Flowers_{run.name}.zip"
    draft = archive.with_name(archive.name + ".part")
    with ZipFile(draft, "w", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
        for path in [*files, manifest]:
            bundle.write(path, f"{run.name}/{path.relative_to(run).as_posix()}")
    with ZipFile(draft) as bundle:
        invalid = bundle.testzip()
        if invalid:
            raise ValueError(f"Damaged archive member: {invalid}")
    draft.replace(archive)
    checksum_path = archive.with_suffix(".zip.sha256")
    checksum_path.write_text(f"{sha256(archive)}  {archive.name}\n", encoding="utf-8")

    if publish:
        destination = results / "published" / run.name
        for source in [*files, manifest]:
            if source.suffix not in TEXT_SUFFIXES:
                continue
            target = destination / source.relative_to(run)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        shutil.copyfile(checksum_path, destination / "archive-sha256.txt")
    return archive


def package_course(project, dataset, target):
    if not dataset.is_file():
        raise FileNotFoundError("Pass the original TF Flowers archive")
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "TF_Flowers_MSML603_code_and_data.zip"
    draft = archive.with_name(archive.name + ".part")
    sources = [
        project / "README.md",
        project / "requirements.txt",
        *sorted((project / "flowers").glob("*.py")),
        *sorted((project / "tests").glob("*.py")),
        *sorted((project / "scripts").glob("*.sh")),
    ]
    with ZipFile(draft, "w", compression=ZIP_DEFLATED) as bundle:
        for source in sources:
            bundle.write(source, source.relative_to(project).as_posix())
        bundle.write(dataset, "data/flower_photos.tgz", compress_type=ZIP_STORED)
    with ZipFile(draft) as bundle:
        invalid = bundle.testzip()
        if invalid:
            raise ValueError(f"Damaged archive member: {invalid}")
    draft.replace(archive)
    return archive
