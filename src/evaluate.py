import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from . import config
from .utils import atomic_output

LEGACY_SPLIT = "legacy_grouped_v0"


def select_threshold(labels, probabilities):
    # Sweep validation F1 on the same grid as the original experiments.
    thresholds = np.linspace(0.10, 0.90, 161)
    positive = probabilities[:, None] >= thresholds
    true_positive = (positive & (labels[:, None] == 1)).sum(axis=0)
    denominator = positive.sum(axis=0) + labels.sum()
    scores = 2 * true_positive / denominator
    return float(thresholds[scores.argmax()])


def metrics(labels, probabilities, threshold):
    predicted = np.asarray(probabilities, dtype=np.float64) >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
        "false_positive_rate": float(fp / (fp + tn)), "false_negative_rate": float(fn / (fn + tp)),
    }


def prefixed_metrics(partition, values):
    return {f"{partition}_{key}": value for key, value in values.items()}


def write_comparison(rows, path=config.REPORT):
    """Keep the original benchmark and replace the rows for the current protocol."""
    previous = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()
    if not previous.empty:
        if "split_policy" not in previous:
            previous.insert(0, "split_policy", LEGACY_SPLIT)
            test_columns = {column.removeprefix("test_"): column for column in rows[0] if column.startswith("test_")}
            previous = previous.rename(columns=test_columns)
        previous = previous.loc[previous["split_policy"].ne(config.SPLIT_POLICY)]
    report = pd.concat([previous, pd.DataFrame(rows)], ignore_index=True)
    order = ["split_policy", "model", "data_fingerprint", "mlflow_run_id", "threshold", "training_time_seconds"]
    report = report.reindex(columns=order + [column for column in report if column not in order])
    with atomic_output(path) as pending:
        report.to_csv(pending, index=False)
    return path
