"""Plot only completed experiments: python compare_models.py."""
import os
from pathlib import Path
from tempfile import gettempdir

os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "sms_scam_matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.dataset import load_splits
from src.inference import load_bundle

NAMES = {"word_tfidf_lr": "Word TF-IDF + LR", "char_tfidf_lr": "Char TF-IDF + LR",
         "char_tfidf_mlp": "Char TF-IDF + MLP", "char_cnn": "Character CNN",
         "sentence_state_lstm": "Sentence-State LSTM", "word_char_ensemble": "Word + Char Ensemble"}


def main():
    if not config.REPORT.exists():
        raise SystemExit("No experimental results. Train all five models, then run main.py --mode evaluate.")
    frame = pd.read_csv(config.REPORT)
    search = pd.read_csv(config.REPORT.with_name("configurations.csv"))
    splits = load_splits()
    fingerprint = splits.fingerprint
    test_size = len(splits.test)
    test_scams = int(splits.test.label.eq("scam").sum())
    validation_scams = int(splits.validation.label.eq("scam").sum())
    majority_accuracy = float(splits.test.label.eq("normal").mean())
    expected = set(config.MODELS) | ({"word_char_ensemble"} if (config.MODEL_DIR / "ensemble.json").exists() else set())
    if set(frame.model) != expected or len(frame) != len(expected):
        raise ValueError("Evaluation must contain every model and the frozen ensemble.")
    if set(frame.data_fingerprint) != {fingerprint} or set(search.data_fingerprint) != {fingerprint}:
        raise ValueError("Results belong to a different dataset/split.")
    for row in frame.itertuples():
        if row.model == "word_char_ensemble":
            from src.ensemble import load_spec
            spec = load_spec()
            if row.threshold != spec["threshold"] or row.data_fingerprint != spec["data_fingerprint"]:
                raise ValueError("Ensemble results are stale.")
            continue
        bundle = load_bundle(row.model)
        if not (bundle["threshold"] == row.threshold and bundle["data_fingerprint"] == fingerprint and bundle["configuration"] == row.configuration
                and np.isclose(bundle["training"]["training_time_seconds"], row.training_time_seconds,
                               rtol=1e-12, atol=0)):
            raise ValueError("Checkpoint changed since evaluation. Evaluate again.")
    labels = [NAMES[row.model] + f"\nt={row.threshold:.2f}" + (" | MAIN" if row.model == config.FINAL_MODEL else "") for row in frame.itertuples()]
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(frame))
    for i, metric in enumerate(("accuracy", "precision", "recall", "f1")):
        ax.bar(x + (i - 1.5) * 0.19, frame[f"test_{metric}"], 0.19, label=metric.title())
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.12), ylabel="Score", title=f"Test: {test_size} SMS | validation-selected thresholds")
    ax.tick_params(axis="x", labelrotation=15)
    ax.axhline(majority_accuracy, color="gray", linestyle=":",
               label=f"Always-normal accuracy ({majority_accuracy:.2f})")
    ax.legend(ncol=3)
    fig.tight_layout(); fig.savefig(config.REPORT.with_name("metrics.png"), dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, row in zip(axes.flat, frame.itertuples()):
        matrix = np.array([[row.test_true_negatives, row.test_false_positives],
                           [row.test_false_negatives, row.test_true_positives]], dtype=int)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=test_size)
        for (y, x), value in np.ndenumerate(matrix):
            ax.text(x, y, str(value), ha="center", va="center", color="white" if value > test_size / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Scam"],
               yticklabels=["Normal", "Scam"], xlabel="Predicted", ylabel="Actual", title=NAMES[row.model] + f" (t={row.threshold:.2f})")
    if len(frame) < 6:
        axes.flat[-1].axis("off")
    fig.tight_layout(); fig.savefig(config.REPORT.with_name("confusion_matrices.png"), dpi=160); plt.close(fig)

    # Compare validation thresholds rather than historical fixed-0.5 architecture scores.
    import json
    selection = json.loads((config.REPORT.parent / "thresholds/selected_thresholds.json").read_text())
    threshold_search = pd.read_csv(config.REPORT.parent / "thresholds/validation_search.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, name in zip(axes.flat, config.MODELS):
        subset = threshold_search[threshold_search.model.eq(name)].sort_values("threshold")
        for metric in ("precision", "recall", "f1"):
            ax.plot(subset.threshold, subset[metric], marker="o", label=metric.title())
        ax.axvline(selection["models"][name]["threshold"], color="gray", linestyle="--", label="Selected")
        ax.set(title=NAMES[name], xlabel="Threshold", ylabel="Validation score", ylim=(0, 1.05), xticks=subset.threshold)
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(config.REPORT.with_name("threshold_comparison.png"), dpi=160)
    plt.close(fig)

    lines = [f"Final model: {NAMES[config.FINAL_MODEL]}. Other models are baselines or experimental candidates.",
             "Individual thresholds: validation F1/Recall. Ensemble: validation F1 subject to no more FP/no lost recall versus MLP."]
    for row in frame.itertuples():
        lines.append(f"{NAMES[row.model]}: threshold={row.threshold:.2f}, test Accuracy={row.test_accuracy:.3f}, "
                     f"Precision={row.test_precision:.3f}, Recall={row.test_recall:.3f}, F1={row.test_f1:.3f}; "
                     f"FP={row.test_false_positives}, FN={row.test_false_negatives}.")
    report = "\n".join(lines) + "\n"
    config.REPORT.with_name("analysis.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Plots saved to {config.REPORT.parent}")


if __name__ == "__main__":
    main()
