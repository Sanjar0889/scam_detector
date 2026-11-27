import random
from time import perf_counter

import joblib
import numpy as np
import torch
from torch import nn

from . import config
from .dataset import binary_labels
from .evaluate import metrics, prefixed_metrics, select_threshold, write_comparison
from .inference import BUNDLE_VERSION, bundle_path, load_bundle, runtime_device
from .model import TextModel
from .utils import atomic_output


def _fit_logistic(model, train_features, train_labels, validation_features, validation_labels):
    best = None
    for c_value in model.options["c_values"]:
        model.fit_logistic(train_features, train_labels, c_value, config.SEED)
        probabilities = model.probabilities(validation_features)
        threshold = select_threshold(validation_labels, probabilities)
        score = metrics(validation_labels, probabilities, threshold)["f1"]
        if best is None or score > best[0]:
            best = score, model.estimator, threshold, c_value
    _, model.estimator, model.threshold, selected_c = best
    return {"selected_c": selected_c}


def _loss_epoch(model, loader, criterion, optimizer=None):
    model.estimator.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for features, labels in loader:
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
    for epoch in range(1, options["epochs"] + 1):
        train_loss = _loss_epoch(model, train_loader, criterion, optimizer)
        validation_loss = _loss_epoch(model, validation_loader, criterion)
        if not np.isfinite([train_loss, validation_loss]).all():
            raise ValueError(f"{model.name} encountered non-finite loss.")
        print(f"  epoch {epoch:02d}  train {train_loss:.4f}  validation {validation_loss:.4f}", flush=True)
        if mlflow is not None:
            mlflow.log_metrics({"train_loss": train_loss, "validation_loss": validation_loss}, step=epoch)
        if validation_loss < best_loss - 1e-5:
            best_loss, best_epoch = validation_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.estimator.state_dict().items()}
        elif epoch - best_epoch >= options["patience"]:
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
    for name, options in config.MODELS.items():
        print(f"Training {name} on {device}", flush=True)
        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=name) as run:
            mlflow.log_params({
                **options, "model": name, "device": device, "seed": config.SEED,
                "data_fingerprint": splits.fingerprint, "split_policy": config.SPLIT_POLICY,
                "train_rows": len(splits.train), "validation_rows": len(splits.validation),
                "test_rows": len(splits.test),
            })
            model, training, validation = fit_model(name, options, splits, device, mlflow)
            mlflow.log_metrics({
                **training, **prefixed_metrics("validation", validation), "threshold": model.threshold,
            })
            bundle = {
                **model.bundle(), "version": BUNDLE_VERSION, "data_fingerprint": splits.fingerprint,
                "run_id": run.info.run_id, "training": training, "validation": validation,
            }
            with atomic_output(bundle_path(name)) as pending:
                joblib.dump(bundle, pending, compress=3)
            print(f"  validation F1 {validation['f1']:.4f}", flush=True)


def evaluate_all(splits):
    missing = [name for name in config.MODELS if not bundle_path(name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing trained models: {', '.join(missing)}. Run --mode train first.")
    device = runtime_device()
    labels = binary_labels(splits.test)
    rows = []
    for name in config.MODELS:
        bundle = load_bundle(name)
        if bundle["data_fingerprint"] != splits.fingerprint:
            raise ValueError(f"{name} was trained on a different dataset or split. Run --mode train first.")
        model = TextModel.from_bundle(bundle, device)
        probabilities = model.probabilities(model.features(splits.test["text_norm"]))
        test = metrics(labels, probabilities, model.threshold)
        rows.append({
            "split_policy": config.SPLIT_POLICY, "model": name, "data_fingerprint": splits.fingerprint,
            "mlflow_run_id": bundle["run_id"], "threshold": model.threshold, **bundle["training"],
            **prefixed_metrics("validation", bundle["validation"]), **prefixed_metrics("test", test),
        })
        print(f"{name}: test F1 {test['f1']:.4f}, recall {test['recall']:.4f}", flush=True)
    client = _mlflow().MlflowClient()
    for row in rows:
        previous = client.get_run(row["mlflow_run_id"]).data.metrics
        for key, value in row.items():
            if key.startswith("test_") and previous.get(key) != value:
                client.log_metric(row["mlflow_run_id"], key, value)
    return write_comparison(rows)
