"""Evaluate the proposal's three classifiers and the majority-class baseline."""
from dataclasses import dataclass
import json
from time import perf_counter
import warnings

import joblib
import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .common import FOLDS, SEED, append_row, class_scores, environment, metrics, write_json
from .data import load_rgb, partition
from .evaluation import append_summary, fold_summary, prediction_records, write_evaluation

HSV_DIMS = 48
HOG_DIMS = 1764


@dataclass
class Trial:
    parameters: dict
    metrics: list
    predictions: list


def features_for_images(root, rows):
    hsv_vectors = np.empty((len(rows), HSV_DIMS), dtype=np.float32)
    hog_vectors = np.empty((len(rows), HOG_DIMS), dtype=np.float32)
    seconds = {"image_decode": 0.0, "hsv": 0.0, "hog": 0.0}
    for index, row in enumerate(rows):
        start = perf_counter()
        rgb = np.asarray(load_rgb(root / row["path"]).resize((128, 128), Image.Resampling.BILINEAR))
        decoded = perf_counter()

        hsv = rgb2hsv(rgb)
        histograms = [np.histogram(hsv[:, :, channel], bins=16, range=(0, 1))[0] for channel in range(3)]
        hsv_vectors[index] = np.concatenate([bins / bins.sum() for bins in histograms])
        after_hsv = perf_counter()

        hog_vectors[index] = hog(
            rgb2gray(rgb), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys",
        )
        after_hog = perf_counter()
        seconds["image_decode"] += decoded - start
        seconds["hsv"] += after_hsv - decoded
        seconds["hog"] += after_hog - after_hsv

    start = perf_counter()
    matrices = {
        "majority_only": np.zeros((len(rows), 1), dtype=np.uint8),
        "hsv": hsv_vectors,
        "hsv_hog": np.concatenate((hsv_vectors, hog_vectors), axis=1),
    }
    seconds["concatenation"] = perf_counter() - start
    return matrices, seconds


def feature_time(seconds, features):
    if features == "majority_only":
        return 0.0
    base = seconds["image_decode"] + seconds["hsv"]
    return base if features == "hsv" else base + seconds["hog"] + seconds["concatenation"]


def experiment_specs(smoke):
    specs = [("majority", "majority_only", [{"strategy": "most_frequent"}])]
    for features in ("hsv", "hsv_hog"):
        specs.extend([
            ("logistic", features, [{"C": c, "max_iter": 2000} for c in ([1.0] if smoke else [0.1, 1.0, 10.0])]),
            ("rbf_svm", features, [{"C": c, "kernel": "rbf", "gamma": "scale"} for c in ([1.0] if smoke else [0.1, 1.0, 10.0])]),
            ("random_forest", features, [
                {"max_depth": depth, "n_estimators": 8 if smoke else 200, "min_samples_leaf": 1}
                for depth in ([5] if smoke else [5, 10, None])
            ]),
        ])
    return specs


def make_estimator(model, parameters, jobs):
    if model == "majority":
        return DummyClassifier(**parameters)
    if model == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(**parameters, random_state=SEED))
    if model == "rbf_svm":
        return make_pipeline(StandardScaler(), SVC(**parameters, random_state=SEED))
    if model == "random_forest":
        return RandomForestClassifier(**parameters, random_state=SEED, n_jobs=jobs)
    raise ValueError(f"Unrecognized model: {model}")


def fit(estimator, matrix, labels):
    start = perf_counter()
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(matrix, labels)
    fit_seconds = perf_counter() - start
    classifier = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    iterations = getattr(classifier, "n_iter_", [])
    return fit_seconds, json.dumps([str(warning.message) for warning in messages]), json.dumps(np.atleast_1d(iterations).tolist())


def timed_predict(estimator, matrix):
    start = perf_counter()
    predicted = estimator.predict(matrix)
    return predicted, perf_counter() - start


def select_trial(directory, experiment, model, features, configurations, matrix, labels, folds, rows, jobs):
    trials = []
    for number, parameters in enumerate(configurations, start=1):
        fold_metrics = []
        validation_predictions = []
        for fold in range(1, FOLDS + 1):
            train = folds != fold
            valid = folds == fold
            estimator = make_estimator(model, parameters, jobs)
            fit_seconds, warning_text, iterations = fit(estimator, matrix[train], labels[train])
            train_predicted, train_pred_seconds = timed_predict(estimator, matrix[train])
            valid_predicted, valid_pred_seconds = timed_predict(estimator, matrix[valid])
            train_metrics = metrics(labels[train], train_predicted)
            valid_metrics = metrics(labels[valid], valid_predicted)
            score_name, scores = class_scores(estimator, matrix[valid])
            validation_predictions.extend(prediction_records(
                experiment, "validation", [rows[index] for index in np.flatnonzero(valid)], valid_predicted, scores, score_name,
            ))
            append_row(directory / "cv_trials.csv", {
                "experiment": experiment, "model": model, "features": features, "trial": number, "fold": fold,
                "parameters": json.dumps(parameters, sort_keys=True), "seed": SEED,
                "train_count": int(train.sum()), "validation_count": int(valid.sum()),
                "train_accuracy": train_metrics["accuracy"], "train_macro_f1": train_metrics["macro_f1"],
                "validation_accuracy": valid_metrics["accuracy"], "validation_macro_f1": valid_metrics["macro_f1"],
                "fit_seconds": fit_seconds, "train_predict_seconds": train_pred_seconds,
                "validation_predict_seconds": valid_pred_seconds, "iterations": iterations, "warnings": warning_text,
            })
            fold_metrics.append(valid_metrics)

        cv = fold_summary(fold_metrics)
        append_row(directory / "cv_trial_summary.csv", {
            "experiment": experiment, "trial": number, "parameters": json.dumps(parameters, sort_keys=True), **cv,
        })
        trials.append(Trial(parameters, fold_metrics, validation_predictions))

    # max retains the earliest configured trial if mean validation Macro-F1 ties.
    return max(trials, key=lambda trial: np.mean([fold["macro_f1"] for fold in trial.metrics]))


def run_classic(root, run, jobs, smoke):
    result = run / "classic"
    result.mkdir(exist_ok=False)
    specs = experiment_specs(smoke)
    write_json(result / "config.json", {
        "mode": "smoke" if smoke else "standard", "worker_threads": jobs, "seed": SEED, "environment": environment(),
        "feature_spec": {"resize": [128, 128], "hsv_bins_per_channel": 16, "hsv_dimension": HSV_DIMS,
                         "hog_dimension": HOG_DIMS, "hog_orientations": 9, "hog_pixels_per_cell": [16, 16],
                         "hog_cells_per_block": [2, 2], "hog_normalization": "L2-Hys"},
        "experiment_specs": specs,
    })
    dev_rows, dev_labels, dev_folds = partition(run, "development")
    with threadpool_limits(limits=jobs):
        dev_matrices, dev_feature_timings = features_for_images(root, dev_rows)
        selected = {}
        for model, features, configurations in specs:
            experiment = model if model == "majority" else f"{model}_{features}"
            print(f"Cross-validating {experiment}", flush=True)
            selected[experiment] = select_trial(
                result, experiment, model, features, configurations, dev_matrices[features], dev_labels, dev_folds, dev_rows, jobs,
            )

        write_json(result / "selected.json", {name: trial.parameters for name, trial in selected.items()})
        test_rows, test_labels, _ = partition(run, "test")
        test_matrices, test_feature_timings = features_for_images(root, test_rows)
        write_json(result / "feature_seconds.json", {"development": dev_feature_timings, "test": test_feature_timings, "device": "cpu"})

        for model, features, _ in specs:
            experiment = model if model == "majority" else f"{model}_{features}"
            print(f"Refitting and evaluating {experiment}", flush=True)
            trial = selected[experiment]
            directory = result / experiment
            directory.mkdir()
            estimator = make_estimator(model, trial.parameters, jobs)
            fit_seconds, warning_text, iterations = fit(estimator, dev_matrices[features], dev_labels)
            test_predicted, predict_seconds = timed_predict(estimator, test_matrices[features])
            score_name, scores = class_scores(estimator, test_matrices[features])
            test = prediction_records(experiment, "test", test_rows, test_predicted, scores, score_name)
            test_metrics = write_evaluation(directory, experiment, trial.predictions, test)
            if test_metrics != metrics(test_labels, test_predicted):
                raise RuntimeError("Prediction records do not match test metrics")
            joblib.dump(estimator, directory / "model.joblib", compress=3)
            write_json(directory / "refit.json", {"fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                                                "warnings": json.loads(warning_text), "iterations": json.loads(iterations),
                                                "train_count": len(dev_rows), "test_count": len(test_rows)})
            append_summary(
                result / "summary.csv", experiment, model, features, trial.parameters, fold_summary(trial.metrics), test_metrics,
                {"fit": fit_seconds, "predict": predict_seconds, "dev_features": feature_time(dev_feature_timings, features),
                 "test_features": feature_time(test_feature_timings, features)}, "cpu",
            )
