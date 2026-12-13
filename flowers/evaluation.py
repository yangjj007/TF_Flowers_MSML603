"""Write per-image outputs and the aggregate inputs to figures and tables."""
import json

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .common import CLASSES, LABELS, append_row, metrics, write_rows

PREDICTION_COLUMNS = (
    "experiment", "split", "fold", "sample_id", "path", "true_label", "predicted_label", "score_type",
    *(f"score_{name}" for name in CLASSES),
)


def prediction_records(experiment, split, rows, predicted, scores, score_type):
    if scores.shape != (len(rows), len(CLASSES)):
        raise ValueError("One score per image and class is required")
    result = []
    for row, label_id, values in zip(rows, predicted, scores, strict=True):
        record = {
            "experiment": experiment, "split": split, "fold": row["fold"],
            "sample_id": row["sample_id"], "path": row["path"], "true_label": row["label"],
            "predicted_label": CLASSES[int(label_id)], "score_type": score_type,
        }
        record.update({f"score_{name}": float(value) for name, value in zip(CLASSES, values, strict=True)})
        result.append(record)
    return result


def write_evaluation(directory, experiment, validation, test):
    predictions = validation + test
    write_rows(directory / "predictions.csv", PREDICTION_COLUMNS, predictions)
    write_rows(directory / "test_errors.csv", PREDICTION_COLUMNS, (row for row in test if row["true_label"] != row["predicted_label"]))
    actual = [CLASSES.index(row["true_label"]) for row in test]
    predicted = [CLASSES.index(row["predicted_label"]) for row in test]
    matrix = confusion_matrix(actual, predicted, labels=LABELS)
    precision, recall, class_f1, support = precision_recall_fscore_support(actual, predicted, labels=LABELS, zero_division=0)
    write_rows(directory / "test_confusion.csv", ("experiment", "true_label", "predicted_label", "count"), (
        {"experiment": experiment, "true_label": actual_name, "predicted_label": predicted_name, "count": int(matrix[i, j])}
        for i, actual_name in enumerate(CLASSES)
        for j, predicted_name in enumerate(CLASSES)
    ))
    write_rows(directory / "test_per_class.csv", ("experiment", "class", "precision", "recall", "f1", "support"), (
        {"experiment": experiment, "class": name, "precision": float(precision[i]), "recall": float(recall[i]),
         "f1": float(class_f1[i]), "support": int(support[i])}
        for i, name in enumerate(CLASSES)
    ))
    return metrics(actual, predicted)


def fold_summary(fold_metrics):
    combined = {}
    for name in ("macro_f1", "accuracy"):
        figures = [values[name] for values in fold_metrics]
        combined[f"{name}_mean"] = float(np.mean(figures))
        combined[f"{name}_sd"] = float(np.std(figures, ddof=1))
    return combined


def append_summary(path, experiment, model, features, configuration, cv, test, timings, device):
    append_row(path, {
        "experiment": experiment, "model": model, "features": features,
        "selected_configuration": json.dumps(configuration, sort_keys=True),
        **{f"cv_{key}": value for key, value in cv.items()},
        **{f"test_{key}": test[key] for key in ("macro_f1", "accuracy")},
        "fit_seconds": timings["fit"], "predict_seconds": timings["predict"],
        "development_feature_seconds": timings["dev_features"], "test_feature_seconds": timings["test_features"],
        "device": device,
    })
