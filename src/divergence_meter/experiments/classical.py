from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from divergence_meter.constants import DATA_DIR, RESULTS_DIR
from divergence_meter.evaluation.metrics import calculate_metrics, save_evaluation, select_threshold
from divergence_meter.experiments.common import binary_labels, load_splits
from divergence_meter.tracking import log_outputs, mlflow_run
from divergence_meter.utils import read_json, write_json


def run_classical(config_path: Path, split_dir: Path, results_root: Path, use_mlflow: bool = True) -> Path:
    config = read_json(config_path)
    train, validation, test, dataset_hash = load_splits(split_dir)
    preparation_manifest = read_json(split_dir / "preparation_manifest.json") if (split_dir / "preparation_manifest.json").exists() else {}
    text_column = "text_norm"
    analyzer = "word" if config["model_type"] == "word_tfidf_lr" else "char_wb"
    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=tuple(config["ngram_range"]),
        min_df=config["min_df"],
        max_features=config["max_features"],
        sublinear_tf=config["sublinear_tf"],
        lowercase=False,
        dtype=np.float32,
    )
    train_matrix = vectorizer.fit_transform(train[text_column].astype(str))
    validation_matrix = vectorizer.transform(validation[text_column].astype(str))
    test_matrix = vectorizer.transform(test[text_column].astype(str))
    y_train, y_validation = binary_labels(train), binary_labels(validation)
    candidates: list[dict[str, float]] = []
    selected: tuple[float, LogisticRegression, float] | None = None
    best_f1 = -1.0
    started = time.perf_counter()
    output_dir = results_root / config["experiment_id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = {**config, "dataset_hash": dataset_hash, "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test)}
    with mlflow_run(config["experiment_id"], parameters, enabled=use_mlflow):
        for c_value in config["c_values"]:
            model = LogisticRegression(C=c_value, class_weight=config["class_weight"], max_iter=config["max_iter"], random_state=2026)
            model.fit(train_matrix, y_train)
            probabilities = model.predict_proba(validation_matrix)[:, 1]
            threshold = select_threshold(y_validation, probabilities)
            metrics = calculate_metrics(y_validation, probabilities, threshold)
            candidates.append({"C": float(c_value), **metrics})
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                selected = float(c_value), model, threshold
        assert selected is not None
        selected_c, selected_model, threshold = selected
        test_probabilities = selected_model.predict_proba(test_matrix)[:, 1]
        training_time = time.perf_counter() - started
        metrics = save_evaluation(
            test,
            test_probabilities,
            threshold,
            output_dir,
            {"training_time_seconds": training_time, "best_validation_f1": best_f1, "selected_c": selected_c, "feature_count": train_matrix.shape[1]},
        )
        joblib.dump(vectorizer, output_dir / "vectorizer.joblib")
        joblib.dump(selected_model, output_dir / "model.joblib")
        write_json(candidates, output_dir / "validation_candidates.json")
        write_json(config, output_dir / "config.json")
        write_json(
            {"model_type": config["model_type"], "threshold": threshold, "text_column": text_column, "normalizer": preparation_manifest.get("normalizer", "divergence_meter.data.text.baseline_normalize"), "dataset_hash": dataset_hash, "artifacts": {"vectorizer": "vectorizer.joblib", "model": "model.joblib"}},
            output_dir / "model_manifest.json",
        )
        log_outputs(metrics, output_dir, use_mlflow)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, default=DATA_DIR / "splits")
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    print(run_classical(args.config, args.split_dir, args.results_root, not args.no_mlflow))


if __name__ == "__main__":
    main()
