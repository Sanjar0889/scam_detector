from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "divergence_meter_matplotlib"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from divergence_meter.utils import write_json


def select_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    candidates = np.linspace(0.10, 0.90, 161)
    scores = [f1_score(y_true, probabilities >= threshold, zero_division=0) for threshold in candidates]
    return float(candidates[int(np.argmax(scores))])


def calculate_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities) if len(np.unique(y_true)) == 2 else float("nan"),
        "pr_auc": average_precision_score(y_true, probabilities) if len(np.unique(y_true)) == 2 else float("nan"),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "threshold": threshold,
    }
    return {key: float(value) for key, value in metrics.items()}


def save_evaluation(
    source: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    output_dir: Path,
    metrics_extra: dict[str, Any] | None = None,
) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = source["label"].eq("scam").astype(int).to_numpy()
    predictions = (probabilities >= threshold).astype(int)
    metrics = calculate_metrics(y_true, probabilities, threshold)
    if metrics_extra:
        metrics.update(metrics_extra)
    write_json(metrics, output_dir / "metrics.json")
    report = classification_report(y_true, predictions, target_names=["legit", "scam"], zero_division=0, output_dict=True)
    write_json(report, output_dir / "classification_report.json")
    prediction_frame = source[["id", "text_raw", "label", "source", "script", "group_id"]].copy()
    prediction_frame["scam_probability"] = probabilities
    prediction_frame["predicted_label"] = np.where(predictions == 1, "scam", "legit")
    prediction_frame["is_correct"] = prediction_frame["label"].eq(prediction_frame["predicted_label"])
    prediction_frame.to_csv(output_dir / "test_predictions.csv", index=False)
    prediction_frame.loc[~prediction_frame["is_correct"]].sort_values("scam_probability").to_csv(output_dir / "errors.csv", index=False)
    analysis_rows: list[dict[str, Any]] = []
    enriched = source.copy()
    enriched["truth"] = y_true
    enriched["prediction"] = predictions
    for dimension in ("source", "script", "category"):
        if dimension not in enriched:
            continue
        for value, group in enriched.groupby(dimension, dropna=False):
            group_truth = group["truth"].to_numpy()
            group_prediction = group["prediction"].to_numpy()
            group_matrix = confusion_matrix(group_truth, group_prediction, labels=[0, 1])
            tn, fp, fn, tp = group_matrix.ravel()
            analysis_rows.append(
                {
                    "dimension": dimension,
                    "value": value,
                    "rows": len(group),
                    "accuracy": float((group_truth == group_prediction).mean()),
                    "false_positives": int(fp),
                    "false_negatives": int(fn),
                    "true_positives": int(tp),
                    "true_negatives": int(tn),
                }
            )
    pd.DataFrame(analysis_rows).to_csv(output_dir / "error_analysis_by_group.csv", index=False)

    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["legit", "scam"], yticklabels=["legit", "scam"], ax=axis)
    axis.set(xlabel="Predicted", ylabel="True", title="Test confusion matrix")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)
    with (output_dir / "classification_report.txt").open("w", encoding="utf-8") as handle:
        handle.write(classification_report(y_true, predictions, target_names=["legit", "scam"], zero_division=0))
    return metrics
