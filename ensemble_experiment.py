"""Freeze an ensemble using validation, then evaluate the fixed choice on test."""
import argparse
import hashlib
import json

import pandas as pd
import numpy as np

from src import config
from src.dataset import atomic_output, binary_labels, load_splits, prediction_frame
from src.ensemble import MEMBERS, NAME, SPEC, combine, load_spec, optimize, select_main_model
from src.evaluate import metrics, prefixed_metrics
from src.inference import bundle_path, load_bundle, runtime_device
from src.model import TextModel

OUTPUT = config.REPORT.parent / "ensemble"


def models():
    device = runtime_device()
    return {name: TextModel.from_bundle(load_bundle(name), device) for name in MEMBERS}


def tune(validation, fingerprint):
    if SPEC.exists():
        raise ValueError("Ensemble specification already exists. Archive it before retuning.")
    fitted = models()
    scores = {name: model.probabilities(model.features(validation.text_norm)) for name, model in fitted.items()}
    labels = binary_labels(validation)
    candidates, best = optimize(labels, scores[MEMBERS[0]], scores[MEMBERS[1]])
    baseline = metrics(labels, scores["char_tfidf_mlp"], fitted["char_tfidf_mlp"].threshold)
    unconstrained = best
    feasible = [row for row in candidates if row["false_positives"] <= baseline["false_positives"]
                and row["recall"] >= baseline["recall"]]
    if feasible:
        best = max(feasible, key=lambda row: (row["f1"], -row["false_positives"], row["recall"],
                                              -abs(row["threshold"]-.5), -abs(row["word_weight"]-.5)))
    # Set the adoption rule before accessing test: improve F1 without more false alarms or lost recall.
    adopted = (best["f1"] > baseline["f1"] and best["false_positives"] <= baseline["false_positives"]
               and best["recall"] >= baseline["recall"])
    eligible = adopted
    main_candidates = []
    for name in config.MODELS:
        model = TextModel.from_bundle(load_bundle(name), runtime_device())
        probabilities = model.probabilities(model.features(validation.text_norm))
        main_candidates.append({"model": name, "threshold": model.threshold, **metrics(labels, probabilities, model.threshold)})
    if eligible:
        main_candidates.append({"model": NAME, **best})
    selected_model = select_main_model(main_candidates)
    adopted = selected_model == NAME
    spec = {"name": NAME, "data_fingerprint": fingerprint,
            "weights": {MEMBERS[0]: best["word_weight"], MEMBERS[1]: best["char_weight"]},
            "threshold": best["threshold"], "validation": best, "adopted": adopted,
            "unconstrained_validation_best": unconstrained,
            "eligible_against_mlp": eligible, "selected_model": selected_model,
            "main_selection_rule": "Highest validation F1, fewer FP, higher recall; prefer single model on exact ties. Ensemble must also improve F1 without more FP or lower recall than MLP.",
            "validation_model_candidates": main_candidates,
            "search": "Word weight 0.05..0.95 step 0.05; char weight=1-word; threshold 0.10..0.90 step 0.01",
            "criterion": "Require FP <= MLP and recall >= MLP on validation; maximize F1, fewer FP, higher recall, threshold nearest 0.5, weight nearest 0.5. Fallback: unconstrained best (not adopted).",
            "adoption_rule": "Validation F1 strictly exceeds MLP, FP no higher, recall no lower; then win main selection against all five individual models",
            "checkpoint_sha256": {name: hashlib.sha256(bundle_path(name).read_bytes()).hexdigest() for name in MEMBERS}}
    with atomic_output(OUTPUT / "validation_search.csv") as pending:
        pd.DataFrame(candidates).to_csv(pending, index=False)
    with atomic_output(SPEC) as pending:
        pending.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps(spec, indent=2))


def evaluate(splits):
    spec = load_spec()
    if spec["data_fingerprint"] != splits.fingerprint:
        raise ValueError("Ensemble specification belongs to different data/splits.")
    fitted = models()
    rows = {name: {"model": name, "threshold": model.threshold} for name, model in fitted.items()}
    rows[NAME] = {"model": NAME, "threshold": spec["threshold"], "word_weight": spec["weights"][MEMBERS[0]],
                  "char_weight": spec["weights"][MEMBERS[1]]}
    predictions = []
    for split, frame in (("train", splits.train), ("validation", splits.validation), ("test", splits.test)):
        scores = {name: model.probabilities(model.features(frame.text_norm)) for name, model in fitted.items()}
        scores[NAME] = combine(scores, spec)
        for name, probabilities in scores.items():
            row = rows[name]
            row.update(prefixed_metrics(split, metrics(binary_labels(frame), probabilities, row["threshold"])))
            row.update(data_fingerprint=splits.fingerprint, role="main" if name == config.FINAL_MODEL else "experimental" if name == NAME else "baseline")
            if split == "test":
                answer = prediction_frame(frame, name, probabilities, row["threshold"])
                predictions.append(answer)
    comparison = pd.DataFrame(rows.values())
    for name, frame in (("comparison.csv", comparison), ("test_predictions.csv", pd.concat(predictions))):
        with atomic_output(OUTPUT / name) as pending:
            frame.to_csv(pending, index=False)
    # Keep the other three trained models as baselines in the full project comparison.
    existing = pd.read_csv(config.REPORT)
    existing = existing[~existing.model.eq(NAME)]
    existing["role"] = "baseline" if spec["adopted"] else existing["role"]
    full = pd.concat([existing, comparison[comparison.model.eq(NAME)]], ignore_index=True)
    with atomic_output(config.REPORT) as pending:
        full.to_csv(pending, index=False)
    configurations = pd.read_csv(config.REPORT.with_name("configurations.csv"))
    configurations = configurations[~configurations.model.eq(NAME)]
    configurations["role"] = "baseline" if spec["adopted"] else configurations["role"]
    ensemble_configuration = {"model": NAME, "configuration": 1, "selected": True,
                              "threshold": spec["threshold"], "options": json.dumps(spec["weights"]),
                              "data_fingerprint": splits.fingerprint, "role": rows[NAME]["role"],
                              **{key: value for key, value in rows[NAME].items() if key.startswith("validation_")}}
    with atomic_output(config.REPORT.with_name("configurations.csv")) as pending:
        pd.concat([configurations, pd.DataFrame([ensemble_configuration])], ignore_index=True).to_csv(pending, index=False)
    old_predictions = pd.read_csv(config.REPORT.with_name("test_predictions.csv"),
                                  dtype={column: str for column in splits.test.columns}, keep_default_na=False)
    old_predictions = old_predictions[~old_predictions.model.eq(NAME)]
    with atomic_output(config.REPORT.with_name("test_predictions.csv")) as pending:
        pd.concat([old_predictions, predictions[-1]], ignore_index=True).to_csv(pending, index=False)
    with atomic_output(config.REPORT.with_name("test_result.csv")) as pending:
        pending.write_bytes(config.REPORT.with_name("test_predictions.csv").read_bytes())
    plot(comparison)
    print(comparison[["model", "threshold", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_false_positives", "test_false_negatives"]].to_string(index=False))


def plot(frame):
    import os
    from pathlib import Path
    from tempfile import gettempdir
    os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "sms_scam_matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{row.model}\nt={row.threshold:.2f}" for row in frame.itertuples()]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(frame))
    for i, metric in enumerate(("accuracy", "precision", "recall", "f1")):
        ax.bar(x + (i-1.5)*.2, frame[f"test_{metric}"], .2, label=metric.title())
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.1), ylabel="Test score", title="Ensemble vs freshly trained components")
    ax.legend(ncol=4)
    fig.tight_layout(); fig.savefig(OUTPUT / "metrics.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, row in zip(axes, frame.itertuples()):
        matrix = np.array([[row.test_true_negatives, row.test_false_positives], [row.test_false_negatives, row.test_true_positives]], dtype=int)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=int(matrix.sum()))
        for (y, x), value in np.ndenumerate(matrix):
            ax.text(x, y, str(value), ha="center", va="center", color="white" if value > matrix.sum() / 2 else "black")
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["Normal","Scam"], yticklabels=["Normal","Scam"],
               xlabel="Predicted", ylabel="Actual", title=f"{row.model}\nt={row.threshold:.2f}")
    fig.tight_layout(); fig.savefig(OUTPUT / "confusion_matrices.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tune", "evaluate"), required=True)
    args = parser.parse_args()
    splits = load_splits()
    tune(splits.validation, splits.fingerprint) if args.mode == "tune" else evaluate(splits)
