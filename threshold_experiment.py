"""Select thresholds on validation, then evaluate frozen choices on test."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from src import config
from src.dataset import atomic_output, binary_labels, load_splits
from src.evaluate import metrics, prefixed_metrics
from src.inference import bundle_path, load_bundle, runtime_device
from src.model import TextModel

OUTPUT = config.REPORT.parent / "thresholds"
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def choose_threshold(labels, scores):
    candidates = [{"threshold": threshold, **metrics(labels, scores, threshold)}
                  for threshold in THRESHOLDS]
    # Maximize scam F1, then Recall; exact ties prefer the threshold nearest 0.5.
    best = max(candidates, key=lambda row: (row["f1"], row["recall"],
                                           -abs(row["threshold"] - 0.5)))
    return candidates, best


def checkpoint_hash(name):
    return hashlib.sha256(bundle_path(name).read_bytes()).hexdigest()


def read_model(name, splits, device):
    bundle = load_bundle(name)
    if bundle["data_fingerprint"] != splits.fingerprint:
        raise ValueError(f"{name}: checkpoint belongs to different data/splits.")
    return TextModel.from_bundle(bundle, device)


def save_csv(frame, filename):
    with atomic_output(OUTPUT / filename) as pending:
        frame.to_csv(pending, index=False)


def tune(splits, device):
    selection_path = OUTPUT / "selected_thresholds.json"
    if selection_path.exists():
        raise ValueError("Threshold choices already exist. Archive results/thresholds before a new experiment.")
    selections, rows = {}, []
    labels = binary_labels(splits.validation)
    for name in config.MODELS:
        model = read_model(name, splits, device)
        scores = model.probabilities(model.features(splits.validation.text_norm))
        candidates, best = choose_threshold(labels, scores)
        selections[name] = {"threshold": best["threshold"], "checkpoint_sha256": checkpoint_hash(name),
                            "validation": {key: value for key, value in best.items() if key != "threshold"}}
        rows.extend({"model": name, **row, "selected": row["threshold"] == best["threshold"]}
                    for row in candidates)
        print(f"{name}: threshold={best['threshold']:.1f}, validation F1={best['f1']:.3f}, "
              f"Precision={best['precision']:.3f}, Recall={best['recall']:.3f}")
    save_csv(pd.DataFrame(rows), "validation_search.csv")
    with atomic_output(selection_path) as pending:
        pending.write_text(json.dumps({"data_fingerprint": splits.fingerprint,
                                       "criterion": "F1, then Recall, then proximity to 0.5",
                                       "models": selections}, indent=2), encoding="utf-8")
    print("Choices frozen using validation only. Run --mode test next.")


def evaluate(splits, device):
    selection = json.loads((OUTPUT / "selected_thresholds.json").read_text(encoding="utf-8"))
    if selection["data_fingerprint"] != splits.fingerprint:
        raise ValueError("Threshold choices belong to different data/splits.")
    # Validate all models before evaluating any test messages.
    for name in config.MODELS:
        if selection["models"][name]["checkpoint_sha256"] != checkpoint_hash(name):
            raise ValueError(f"{name}: checkpoint changed after threshold selection.")
    rows, predictions = [], []
    labels = binary_labels(splits.test)
    for name in config.MODELS:
        model = read_model(name, splits, device)
        scores = model.probabilities(model.features(splits.test.text_norm))
        selected = selection["models"][name]
        threshold = selected["threshold"]
        rows.append({"model": name, "threshold": threshold,
                     **prefixed_metrics("validation", selected["validation"]),
                     **prefixed_metrics("test", metrics(labels, scores, threshold)),
                     **prefixed_metrics("baseline_05_test", metrics(labels, scores, 0.5))})
        answers = splits.test[["id", "text_raw", "label"]].copy()
        answers["model"] = name
        answers["score"] = scores
        answers["threshold"] = threshold
        answers["answer"] = np.where(scores >= threshold, "scam", "normal")
        predictions.append(answers)
    comparison = pd.DataFrame(rows)
    save_csv(comparison, "comparison.csv")
    save_csv(pd.concat(predictions, ignore_index=True), "test_predictions.csv")
    print(comparison[["model", "threshold", "test_accuracy", "test_precision", "test_recall",
                      "test_f1", "baseline_05_test_f1"]].to_string(index=False))
    print(f"Results: {OUTPUT}. Original checkpoints and baseline reports are unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tune", "test"), required=True)
    args = parser.parse_args()
    splits = load_splits()
    (tune if args.mode == "tune" else evaluate)(splits, runtime_device())


if __name__ == "__main__":
    main()
