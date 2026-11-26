from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader

from divergence_meter.constants import DATA_DIR, RESULTS_DIR
from divergence_meter.evaluation.metrics import save_evaluation, select_threshold
from divergence_meter.experiments.common import binary_labels, load_splits
from divergence_meter.models.neural import CharacterCNN, SentenceStateLSTM, SparseFeatureMLP
from divergence_meter.models.vocabulary import SequenceDataset, TextVocabulary
from divergence_meter.tracking import log_outputs, mlflow_run
from divergence_meter.training import SparseMatrixDataset, predict_probabilities, train_binary_model
from divergence_meter.utils import read_json, seed_everything, select_device, write_json


def _loaders_for_sparse(config, train, validation, test):
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=tuple(config["ngram_range"]), min_df=config["min_df"],
        max_features=config["max_features"], sublinear_tf=True, lowercase=False, dtype=np.float32,
    )
    train_matrix = vectorizer.fit_transform(train["text_norm"].astype(str)).tocsr()
    validation_matrix = vectorizer.transform(validation["text_norm"].astype(str)).tocsr()
    test_matrix = vectorizer.transform(test["text_norm"].astype(str)).tocsr()
    labels = (binary_labels(train), binary_labels(validation), binary_labels(test))
    datasets = tuple(SparseMatrixDataset(matrix, target) for matrix, target in zip((train_matrix, validation_matrix, test_matrix), labels, strict=True))
    loaders = tuple(DataLoader(dataset, batch_size=config["batch_size"], shuffle=index == 0) for index, dataset in enumerate(datasets))
    model = SparseFeatureMLP(train_matrix.shape[1], config["hidden_dims"], config["dropout"])
    return model, loaders, labels, vectorizer, None


def _loaders_for_sequence(config, train, validation, test):
    level = "char" if config["model_type"] == "char_cnn" else "word"
    vocabulary = TextVocabulary(level=level, min_frequency=1 if level == "char" else 2, max_size=None if level == "char" else 30000)
    vocabulary.fit(train["text_norm"].astype(str).tolist())
    frames = (train, validation, test)
    labels = tuple(binary_labels(frame) for frame in frames)
    datasets = tuple(
        SequenceDataset(frame["text_norm"].astype(str).tolist(), target.tolist(), vocabulary, config["max_length"])
        for frame, target in zip(frames, labels, strict=True)
    )
    loaders = tuple(DataLoader(dataset, batch_size=config["batch_size"], shuffle=index == 0) for index, dataset in enumerate(datasets))
    if config["model_type"] == "char_cnn":
        model = CharacterCNN(len(vocabulary), config["embedding_dim"], config["channels"], config["kernel_sizes"], config["dropout"])
    else:
        model = SentenceStateLSTM(len(vocabulary), config["embedding_dim"], config["hidden_dim"], config["state_steps"], config["dropout"])
    return model, loaders, labels, None, vocabulary


def run_neural(config_path: Path, split_dir: Path, results_root: Path, use_mlflow: bool = True) -> Path:
    config = read_json(config_path)
    seed_everything(2026)
    train, validation, test, dataset_hash = load_splits(split_dir)
    preparation_manifest = read_json(split_dir / "preparation_manifest.json") if (split_dir / "preparation_manifest.json").exists() else {}
    output_dir = results_root / config["experiment_id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if config["model_type"] == "char_tfidf_mlp":
        model, loaders, labels, vectorizer, vocabulary = _loaders_for_sparse(config, train, validation, test)
    else:
        model, loaders, labels, vectorizer, vocabulary = _loaders_for_sequence(config, train, validation, test)
    train_loader, validation_loader, test_loader = loaders
    y_train, y_validation, _ = labels
    positive_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    device = select_device()
    parameters = {**config, "dataset_hash": dataset_hash, "device": device, "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test)}
    with mlflow_run(config["experiment_id"], parameters, enabled=use_mlflow):
        model, history = train_binary_model(
            model, train_loader, validation_loader, device, config["learning_rate"], config["weight_decay"],
            config["epochs"], config["patience"], positive_weight, output_dir,
        )
        validation_probabilities = predict_probabilities(model, validation_loader, device)
        threshold = select_threshold(y_validation, validation_probabilities)
        test_probabilities = predict_probabilities(model, test_loader, device)
        metrics = save_evaluation(
            test, test_probabilities, threshold, output_dir,
            {"training_time_seconds": history["training_time_seconds"], "best_validation_loss": history["best_validation_loss"], "epochs_completed": history["epochs_completed"]},
        )
        checkpoint = {"state_dict": model.state_dict(), "config": config, "dataset_hash": dataset_hash}
        torch.save(checkpoint, output_dir / "model.pt")
        if vectorizer is not None:
            joblib.dump(vectorizer, output_dir / "vectorizer.joblib")
        if vocabulary is not None:
            vocabulary.save(output_dir / "vocabulary.json")
        write_json(config, output_dir / "config.json")
        artifacts = {"model": "model.pt"}
        if vectorizer is not None:
            artifacts["vectorizer"] = "vectorizer.joblib"
        if vocabulary is not None:
            artifacts["vocabulary"] = "vocabulary.json"
        write_json(
            {"model_type": config["model_type"], "threshold": threshold, "text_column": "text_norm", "normalizer": preparation_manifest.get("normalizer", "divergence_meter.data.text.baseline_normalize"), "dataset_hash": dataset_hash, "artifacts": artifacts},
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
    print(run_neural(args.config, args.split_dir, args.results_root, not args.no_mlflow))


if __name__ == "__main__":
    main()
