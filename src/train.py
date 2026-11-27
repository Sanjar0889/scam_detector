import random
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from . import config
from .dataset import atomic_output, binary_labels
from .evaluate import metrics, prefixed_metrics, report_results, select_threshold, source_test_metrics
from .inference import BUNDLE_VERSION, bundle_path, load_bundle, runtime_device
from .model import TextModel


def _fit_logistic(model, train_features, train_labels, validation_features, validation_labels):
    best = None
    with tqdm(model.options["c_values"], desc="  Validation search", unit="candidate", leave=False, disable=None) as candidates:
        for c_value in candidates:
            model.fit_logistic(train_features, train_labels, c_value, config.SEED)
            probabilities = model.probabilities(validation_features)
            threshold = select_threshold(validation_labels, probabilities)
            score = metrics(validation_labels, probabilities, threshold)["f1"]
            if best is None or score > best[0]:
                best = score, model.estimator, threshold, c_value
            candidates.set_postfix(C=c_value, val_f1=f"{score:.4f}", refresh=False)
    _, model.estimator, model.threshold, selected_c = best
    return {"selected_c": selected_c}


def _loss_epoch(model, loader, criterion, optimizer=None, *, show_batches=False):
    model.estimator.train(optimizer is not None)
    total = 0.0
    with (
        torch.set_grad_enabled(optimizer is not None),
        tqdm(loader, desc="    Training batches", unit="batch", leave=False,
             disable=None if show_batches else True) as batches,
    ):
        for features, labels in batches:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = criterion(model.logits(features), labels.to(model.device))
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.estimator.parameters(), max_norm=5.0)
                optimizer.step()
            total += float(loss.detach()) * len(labels)
    return total / len(loader.dataset)


def _fit_neural(model, train_features, train_labels, validation_features, validation_labels, mlflow):
    options = model.options
    train_loader = model.loader(train_features, train_labels, shuffle=True)
    validation_loader = model.loader(validation_features, validation_labels)
    positive_weight = (len(train_labels) - train_labels.sum()) / train_labels.sum()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([positive_weight], dtype=torch.float32, device=model.device))
    optimizer = torch.optim.AdamW(
        model.estimator.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"],
    )
    best_loss, best_epoch, best_state = float("inf"), 0, None
    with tqdm(total=options["epochs"], desc="  Epochs", unit="epoch", leave=False, disable=None) as epochs:
        for epoch in range(1, options["epochs"] + 1):
            train_loss = _loss_epoch(model, train_loader, criterion, optimizer, show_batches=mlflow is not None)
            validation_loss = _loss_epoch(model, validation_loader, criterion)
            if not np.isfinite([train_loss, validation_loss]).all():
                raise ValueError(f"{model.name} encountered non-finite loss.")
            epochs.set_postfix(train=f"{train_loss:.4f}", val=f"{validation_loss:.4f}", refresh=False)
            epochs.update()
            if mlflow is not None:
                mlflow.log_metrics({"train_loss": train_loss, "validation_loss": validation_loss}, step=epoch)
            if validation_loss < best_loss - 1e-5:
                best_loss, best_epoch = validation_loss, epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.estimator.state_dict().items()}
            elif epoch - best_epoch >= options["patience"]:
                tqdm.write(f"  Early stopping at epoch {epoch}. Best validation loss at epoch {best_epoch}.")
                break
    model.estimator.load_state_dict(best_state)
    probabilities = model.probabilities(validation_features)
    model.threshold = select_threshold(validation_labels, probabilities)
    return {"best_epoch": best_epoch, "epochs_completed": epoch, "best_validation_loss": best_loss}


def fit_model(name, options, splits, device, mlflow=None):
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    started = perf_counter()
    model = TextModel.with_training_features(name, options, device, splits.train["text_norm"])
    train_features, train_labels = model.features(splits.train["text_norm"]), binary_labels(splits.train)
    validation_features = model.features(splits.validation["text_norm"])
    validation_labels = binary_labels(splits.validation)
    args = (model, train_features, train_labels, validation_features, validation_labels)
    if model.neural:
        training = _fit_neural(*args, mlflow)
    else:
        training = _fit_logistic(*args)
    training["training_time_seconds"] = perf_counter() - started
    validation = metrics(validation_labels, model.probabilities(validation_features), model.threshold)
    return model, training, validation


def _mlflow():
    import mlflow

    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    return mlflow


def train_all(splits):
    mlflow = _mlflow()
    experiment = mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    device = runtime_device()
    batch = uuid4().hex[:12]
    print(f"MLflow experiment {experiment.name} | training batch {batch}", flush=True)
    with tqdm(config.MODELS.items(), desc="Models", unit="model", disable=None) as experiments:
        for name, options in experiments:
            tqdm.write(f"Training {name} on {device}")
            with mlflow.start_run(
                experiment_id=experiment.experiment_id, run_name=name, tags={"training_batch": batch},
            ) as run:
                mlflow.log_params({
                    **options, "model": name, "device": device, "seed": config.SEED,
                    "data_fingerprint": splits.fingerprint, "split_policy": splits.policy,
                    "train_rows": len(splits.train), "validation_rows": len(splits.validation),
                    "test_rows": len(splits.test),
                })
                model, training, validation = fit_model(name, options, splits, device, mlflow)
                mlflow.log_metrics({
                    **training, **prefixed_metrics("validation", validation), "threshold": model.threshold,
                })
                bundle = {
                    **model.bundle(), "version": BUNDLE_VERSION, "data_fingerprint": splits.fingerprint,
                    "run_id": run.info.run_id, "training_batch": batch, "training": training,
                    "validation": validation,
                }
                with atomic_output(bundle_path(name)) as pending:
                    joblib.dump(bundle, pending, compress=3)
                tqdm.write(f"  Validation F1 {validation['f1']:.4f} | run {run.info.run_id}")


def evaluate_all(splits):
    missing = [name for name in config.MODELS if not bundle_path(name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing trained models: {', '.join(missing)}. Run --mode train first.")
    device = runtime_device()
    labels = binary_labels(splits.test)
    rows = []
    predictions = []
    for name in tqdm(config.MODELS, desc="Evaluate test", unit="model", leave=False, disable=None):
        bundle = load_bundle(name)
        if bundle["data_fingerprint"] != splits.fingerprint:
            raise ValueError(f"{name} was trained on a different dataset or split. Run --mode train first.")
        model = TextModel.from_bundle(bundle, device)
        train_probs = model.probabilities(model.features(splits.train["text_norm"]))
        train = metrics(binary_labels(splits.train), train_probs, model.threshold)
        probabilities = model.probabilities(model.features(splits.test["text_norm"]))
        test = metrics(labels, probabilities, model.threshold)
        answers = splits.test[["id", "text_raw", "label", "source"]].rename(columns={"label": "gt"}).copy()
        answers["model"] = name
        answers["score"] = probabilities
        answers["threshold"] = model.threshold
        answers["answer"] = np.where(probabilities >= model.threshold, "scam", "legit")
        answers["correct"] = answers["answer"].eq(answers["gt"])
        predictions.append(answers)
        rows.append({
            "split_policy": splits.policy, "model": name, "data_fingerprint": splits.fingerprint,
            "mlflow_run_id": bundle["run_id"], "training_batch": bundle.get("training_batch"),
            "threshold": model.threshold, **bundle["training"],
            **prefixed_metrics("train", train), **prefixed_metrics("validation", bundle["validation"]),
            **prefixed_metrics("test", test),
            **source_test_metrics(splits.test["source"], labels, probabilities, model.threshold),
        })
    if len({row["training_batch"] for row in rows}) != 1:
        raise ValueError("Saved models come from different training batches. Finish --mode train first.")
    baseline_f1 = next(row["test_f1"] for row in rows if row["model"] == "word_tfidf_lr")
    for row in rows:
        row["test_f1_vs_word_lr"] = row["test_f1"] - baseline_f1
    client = _mlflow().MlflowClient()
    history = {}
    for row in rows:
        run_id = row["mlflow_run_id"]
        previous = client.get_run(run_id).data.metrics
        for key, value in row.items():
            if key.startswith(("train_", "test_")) and value is not None and previous.get(key) != value:
                client.log_metric(run_id, key, value)
        if row.get("epochs_completed"):
            history[row["model"]] = {
                key: [(point.step, point.value) for point in client.get_metric_history(run_id, key)]
                for key in ("train_loss", "validation_loss")
            }
    report_results(rows, history)
    prediction_path = config.REPORT.with_name("test_predictions.csv")
    with atomic_output(prediction_path) as pending:
        pd.concat(predictions, ignore_index=True).to_csv(pending, index=False)
    print(f"Test predictions: {prediction_path}")
    experiment = client.get_experiment_by_name(config.MLFLOW_EXPERIMENT)
    print(f"MLflow Runs: {config.MLFLOW_UI_URL}/#/experiments/{experiment.experiment_id}/runs?workflowType=machine_learning")
