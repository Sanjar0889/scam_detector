import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from . import config
from .dataset import atomic_output

LEGACY_SPLIT = "legacy_grouped_v0"
SCORES = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "Average precision",
}
ERRORS = {
    "true_negatives": "TN", "false_positives": "FP", "false_negatives": "FN",
    "true_positives": "TP", "false_positive_rate": "FPR", "false_negative_rate": "FNR",
}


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
    order = [
        "split_policy", "model", "data_fingerprint", "training_batch", "mlflow_run_id",
        "threshold", "training_time_seconds",
    ]
    report = report.reindex(columns=order + [column for column in report if column not in order])
    with atomic_output(path) as pending:
        report.to_csv(pending, index=False)
    return path


def _report_tables(frame):
    for partition in ("validation", "test"):
        title = partition.capitalize()
        for group_title, metrics_names in (("metrics", SCORES), ("confusion counts and error rates", ERRORS)):
            renamed = {f"{partition}_{key}": name for key, name in metrics_names.items()}
            yield f"{title} {group_title}", frame[["model", *renamed]].rename(columns=renamed)

    training = {
        "threshold": "Threshold", "training_time_seconds": "Train (s)", "selected_c": "Selected C",
        "epochs_completed": "Epochs", "best_epoch": "Best epoch", "best_validation_loss": "Best val loss",
        "test_f1_vs_word_lr": "Test F1 vs word LR",
    }
    details = frame[["model", *training]].copy()
    for column in ("epochs_completed", "best_epoch"):
        details[column] = details[column].astype("Int64")
    yield "Training and baseline comparison", details.rename(columns=training)


def _format_table(frame):
    def format_value(value):
        if pd.isna(value):
            return "-"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value)

    return [[format_value(value) for value in row] for row in frame.itertuples(index=False, name=None)]


def report_results(rows):
    csv_path = write_comparison(rows, config.REPORT)
    frame = pd.DataFrame(rows)
    best_f1 = max(frame["test_f1"])
    best_names = ", ".join(frame.loc[frame["test_f1"].eq(best_f1), "model"])
    comparison = f"Highest test F1 {best_f1:.4f} by {best_names}."
    batch = rows[0].get("training_batch") or "existing benchmark"
    lines = [
        "# Divergence Meter model comparison", "",
        f"Training batch `{batch}` on split `{config.SPLIT_POLICY}`.", "",
        comparison, "",
        "Thresholds come from validation. Test metrics describe the held-out benchmark.", "",
    ]
    for title, table in _report_tables(frame):
        displayed = _format_table(table)
        header = list(table.columns)
        lines.extend([f"## {title}", "", "| " + " | ".join(header) + " |",
                      "| " + " | ".join(["---"] * len(header)) + " |"])
        lines.extend("| " + " | ".join(row) + " |" for row in displayed)
        lines.append("")
        print(f"\n{title}")
        print(pd.DataFrame(displayed, columns=header).to_string(index=False))
    lines.extend(["The CSV also retains the two historical baseline rows separately.", ""])
    with atomic_output(config.REPORT_MARKDOWN) as pending:
        pending.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{comparison}")
    print(f"CSV: {csv_path}\nMarkdown: {config.REPORT_MARKDOWN}")
