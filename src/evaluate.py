import os
from pathlib import Path
from tempfile import gettempdir

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from . import config
from .dataset import HF_SOURCE, atomic_output

SCORES = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "Average precision",
}
ERRORS = {
    "true_negatives": "TN", "false_positives": "FP", "false_negatives": "FN",
    "true_positives": "TP", "false_positive_rate": "FPR", "false_negative_rate": "FNR",
}
TEST_SOURCES = {"local": "synthetic_programmatic", "hf": HF_SOURCE}
SHORT_NAMES = {
    "word_tfidf_lr": "Word TF-IDF + LR",
    "char_tfidf_lr": "Char TF-IDF + LR",
    "char_tfidf_mlp": "Char TF-IDF + MLP",
    "char_cnn": "Character CNN",
    "sentence_state_lstm": "Sentence-State LSTM",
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


def source_test_metrics(sources, labels, probabilities, threshold):
    values = {}
    for key, source in TEST_SOURCES.items():
        take = sources.eq(source).to_numpy()
        predicted = np.asarray(probabilities[take], dtype=np.float64) >= threshold
        actual = labels[take]
        values[f"test_{key}_rows"] = int(take.sum())
        values[f"test_{key}_scams"] = int(actual.sum())
        values[f"test_{key}_f1"] = float(f1_score(actual, predicted, zero_division=0)) if actual.any() else None
    return values


def write_comparison(rows, path=config.REPORT):
    """Replace the comparison with the rows from one completed batch."""
    report = pd.DataFrame(rows)
    order = [
        "split_policy", "model", "data_fingerprint", "training_batch", "mlflow_run_id",
        "threshold", "training_time_seconds",
    ]
    report = report.reindex(columns=order + [column for column in report if column not in order])
    with atomic_output(path) as pending:
        report.to_csv(pending, index=False)
    return path


def _report_tables(frame):
    for partition in ("train", "validation", "test"):
        title = partition.capitalize()
        for group_title, metrics_names in (("metrics", SCORES), ("confusion counts and error rates", ERRORS)):
            renamed = {f"{partition}_{key}": name for key, name in metrics_names.items()}
            yield f"{title} {group_title}", frame[["model", *renamed]].rename(columns=renamed)

    sources = {
        "test_local_f1": "Template F1", "test_local_rows": "Template rows", "test_local_scams": "Template scams",
        "test_hf_f1": "Gemini F1", "test_hf_rows": "Gemini rows", "test_hf_scams": "Gemini scams",
    }
    yield "Test by data source", frame[["model", *sources]].rename(columns=sources)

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


def _figure(width, height):
    # This also works in a headless Windows terminal without Tcl/Tk.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "divergence-meter-matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width, height), layout="constrained", facecolor="#f5f7fa")
    FigureCanvasAgg(figure)
    return figure


def _save_figure(figure, path):
    with atomic_output(path) as pending:
        figure.savefig(pending, format="png", dpi=150)


def _score_grid(axis, frame, fields, columns, labels, title):
    scores = frame[fields].to_numpy(dtype=float)
    axis.imshow(scores, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_title(title, loc="left", fontweight="bold", pad=10)
    for row, values in enumerate(scores):
        for col, value in enumerate(values):
            axis.text(col, row, f"{value:.4f}" if np.isfinite(value) else "n/a",
                      ha="center", va="center", color="white" if value > 0.62 else "#10283f")


def _summary_plot(frame, path, policy):
    fig = _figure(14, 8)
    from matplotlib.ticker import MaxNLocator

    labels = [SHORT_NAMES.get(name, name) for name in frame["model"]]
    (f1_axis, test_axis), (errors_axis, source_axis) = fig.subplots(2, 2)
    fig.suptitle(f"Divergence Meter | {policy}", fontsize=18, fontweight="bold")
    _score_grid(f1_axis, frame, ["train_f1", "validation_f1", "test_f1"],
                ["Train", "Validation", "Test"], labels, "F1 across data splits")
    _score_grid(test_axis, frame, ["test_accuracy", "test_precision", "test_recall", "test_roc_auc", "test_pr_auc"],
                ["Accuracy", "Precision", "Recall", "ROC-AUC", "Avg. precision"], labels, "Test scores")
    positions = np.arange(len(labels))
    for key, name, offset, color in (
        ("test_false_positives", "False positives", -0.17, "#e28147"),
        ("test_false_negatives", "False negatives", 0.17, "#4074b5"),
    ):
        bars = errors_axis.barh(positions + offset, frame[key], height=0.30, color=color, label=name)
        errors_axis.bar_label(bars, padding=3, fontsize=8)
    errors_axis.set_yticks(positions, labels)
    errors_axis.invert_yaxis()
    errors_axis.margins(x=0.15)
    errors_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    errors_axis.set_xlabel("Number of messages")
    errors_axis.set_title("Test mistakes", loc="left", fontweight="bold")
    errors_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, frameon=False, fontsize=8)
    first = frame.iloc[0]
    sources = [
        f"Templates\n{first.test_local_rows} rows / {first.test_local_scams} scam",
        f"Gemini (HF)\n{first.test_hf_rows} rows / {first.test_hf_scams} scam",
    ]
    _score_grid(source_axis, frame, ["test_local_f1", "test_hf_f1"], sources, labels, "Test F1 by source")
    _save_figure(fig, path)


def _loss_plot(frame, history, path):
    models = [(name, values) for name, values in history.items() if any(values.values())]
    if not models:
        return False
    fig = _figure(5 * len(models), 4)
    from matplotlib.ticker import MaxNLocator

    axes = fig.subplots(1, len(models), squeeze=False)[0]
    fig.suptitle("Neural learning curves | weighted BCE loss", fontsize=16, fontweight="bold")
    for axis, (name, values) in zip(axes, models, strict=True):
        for key, label, color in (
            ("train_loss", "Train", "#4074b5"), ("validation_loss", "Validation", "#e28147"),
        ):
            if values.get(key):
                steps, losses = zip(*sorted(values[key]), strict=True)
                axis.plot(steps, losses, color=color, marker=".", label=label)
        best_epoch = frame.loc[frame["model"].eq(name), "best_epoch"].iloc[0]
        axis.axvline(best_epoch, color="#5d6473", linestyle=":", label=f"Best epoch {int(best_epoch)}")
        axis.set_title(SHORT_NAMES.get(name, name), fontweight="bold")
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_xlim(left=1)
        if all(loss > 0 for points in values.values() for _, loss in points):
            axis.set_yscale("log")
            axis.set_ylabel("Loss (log scale)")
        else:
            axis.set_ylabel("Loss")
            axis.set_ylim(bottom=0)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    _save_figure(fig, path)
    return True


def report_results(rows, history):
    policy = rows[0]["split_policy"]
    csv_path = write_comparison(rows)
    markdown_path = csv_path.with_suffix(".md")
    summary_path = csv_path.with_suffix(".png")
    loss_path = csv_path.with_name(f"{csv_path.stem}_loss.png")
    frame = pd.DataFrame(rows)
    _summary_plot(frame, summary_path, policy)
    has_loss = _loss_plot(frame, history, loss_path)
    best_f1 = max(frame["test_f1"])
    best_names = ", ".join(frame.loc[frame["test_f1"].eq(best_f1), "model"])
    comparison = f"Highest test F1 {best_f1:.4f} by {best_names}."
    batch = rows[0].get("training_batch") or "existing benchmark"
    lines = [
        "# Divergence Meter model comparison", "",
        f"Training batch `{batch}` on split `{policy}`.", "",
        comparison, "",
        f"![Model comparison](./{summary_path.name})", "",
        "Train classification scores are measured after fitting with the same validation-selected thresholds.",
        "They describe fit on seen data. The validation and test scores use held-out rows.", "",
        "Entire scenarios from the local template generator and all existing duplicate groups are held together.",
        "Validation and test contain different scenarios and class proportions, so their F1 scores can differ in either direction.", "",
        "The template generator and the [Gemini dataset on Hugging Face](https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset) both produce synthetic data. These scores describe the benchmark; real-world accuracy requires manually labeled messages.", "",
    ]
    if has_loss:
        lines.extend([f"![Train and validation loss by epoch](./{loss_path.name})", "",
                      "Epoch loss is logged for the three neural models.", ""])
    for title, table in _report_tables(frame):
        displayed = _format_table(table)
        header = list(table.columns)
        lines.extend([f"## {title}", "", "| " + " | ".join(header) + " |",
                      "| " + " | ".join(["---"] * len(header)) + " |"])
        lines.extend("| " + " | ".join(row) + " |" for row in displayed)
        lines.append("")
        print(f"\n{title}")
        print(pd.DataFrame(displayed, columns=header).to_string(index=False))
    with atomic_output(markdown_path) as pending:
        pending.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{comparison}")
    print(f"CSV: {csv_path}\nMarkdown: {markdown_path}\nChart: {summary_path}")
