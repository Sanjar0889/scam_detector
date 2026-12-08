import random
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from . import config
from .dataset import atomic_output, binary_labels, sample_weights, prediction_frame
from .evaluate import metrics, prefixed_metrics, select_threshold
from .inference import BUNDLE_VERSION, bundle_path, load_bundle, runtime_device
from .model import TextModel


def _fit_logistic(model, train_features, train_labels, validation_features, validation_labels, train_weights, validation_weights):
    best = None
    with tqdm(model.options["c_values"], desc="  Validation search", unit="candidate", leave=False, disable=None) as candidates:
        for c_value in candidates:
            model.fit_logistic(train_features, train_labels, c_value, config.SEED, sample_weight=train_weights)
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
    total, total_weight = 0.0, 0.0
    with (
        torch.set_grad_enabled(optimizer is not None),
        tqdm(loader, desc="    Training batches", unit="batch", leave=False,
             disable=None if show_batches else True) as batches,
    ):
        for features, labels, weights in batches:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            weights = weights.to(model.device)
            weighted_losses = criterion(model.logits(features), labels.to(model.device)) * weights
            loss = weighted_losses.sum() / weights.sum()
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.estimator.parameters(), max_norm=5.0)
                optimizer.step()
            total += float(weighted_losses.detach().sum())
            total_weight += float(weights.sum())
    return total / total_weight


def _fit_neural(model, train_features, train_labels, validation_features, validation_labels, train_weights, validation_weights):
    options = model.options
    train_loader = model.loader(train_features, train_labels, shuffle=True, weights=train_weights)
    validation_loader = model.loader(validation_features, validation_labels, weights=validation_weights)
    positive_weight = train_weights[train_labels == 0].sum() / train_weights[train_labels == 1].sum()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([positive_weight], dtype=torch.float32, device=model.device), reduction="none")
    optimizer = torch.optim.AdamW(
        model.estimator.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"],
    )
    best_loss, best_epoch, best_state = float("inf"), 0, None
    with tqdm(total=options["epochs"], desc="  Epochs", unit="epoch", leave=False, disable=None) as epochs:
        for epoch in range(1, options["epochs"] + 1):
            train_loss = _loss_epoch(model, train_loader, criterion, optimizer, show_batches=True)
            validation_loss = _loss_epoch(model, validation_loader, criterion)
            if not np.isfinite([train_loss, validation_loss]).all():
                raise ValueError(f"{model.name} encountered non-finite loss.")
            epochs.set_postfix(train=f"{train_loss:.4f}", val=f"{validation_loss:.4f}", refresh=False)
            epochs.update()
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


def fit_model(name, options, splits, device):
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
    args = (model, train_features, train_labels, validation_features, validation_labels, sample_weights(splits.train), sample_weights(splits.validation))
    if model.neural:
        training = _fit_neural(*args)
    else:
        training = _fit_logistic(*args)
    training["sample_weight_policy"] = "inverse_group_size_mean_normalized"
    training["training_time_seconds"] = perf_counter() - started
    validation = metrics(validation_labels, model.probabilities(validation_features), model.threshold)
    return model, training, validation



def train_all(splits, names=None):
    """Search train/validation only; test is never transformed here."""
    import json
    # Retraining invalidates the frozen threshold experiment. Preserve it before any weights change.
    selection = config.REPORT.parent / "thresholds" / "selected_thresholds.json"
    if selection.exists():
        from datetime import datetime, timezone
        archive = config.ROOT / "Sanjar_dataset" / ("before_retraining_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        archive.mkdir(parents=True)
        config.REPORT.parent.rename(archive / "results")
        config.REPORT.parent.mkdir()
        # The .pt exports describe the previous completed experiment; retain them in history.
        for name in config.MODELS:
            exported = config.MODEL_DIR / f"{name}.pt"
            if exported.exists():
                exported.rename(archive / exported.name)
        ensemble_spec = config.MODEL_DIR / "ensemble.json"
        if ensemble_spec.exists():
            ensemble_spec.rename(archive / ensemble_spec.name)
        config.FINAL_MODEL = "char_tfidf_mlp"
        print(f"Previous final results and thresholds archived in {archive}")
    names = list(config.MODELS) if names is None else names
    device = runtime_device()
    for name in names:
        original = config.MODELS[name]
        base = {key: value for key, value in original.items() if key != "configurations"}
        candidates = original.get("configurations", ({},))
        records, best, best_key = [], None, None
        for index, override in enumerate(candidates, 1):
            options = {**base, **override}
            print(f"Training {name} configuration {index}/{len(candidates)} on {device}", flush=True)
            model, training, validation = fit_model(name, options, splits, device)
            # Validation F1, then recall; equal scores retain the earlier/smaller candidate.
            key = (validation["f1"], validation["recall"])
            records.append({"model": name, "configuration": index,
                            "options": json.dumps(options), "data_fingerprint": splits.fingerprint,
                            **training, **prefixed_metrics("validation", validation)})
            if best_key is None or key > best_key:
                best, best_key = (model.bundle(), training, validation, index), key
        bundle, training, validation, selected = best
        bundle.update(version=BUNDLE_VERSION, data_fingerprint=splits.fingerprint,
                      training=training, validation=validation, configuration=selected)
        # Retain the previous completed experiment rather than silently overwriting it.
        path = bundle_path(name)
        if path.exists():
            from datetime import datetime, timezone
            destination = config.MODEL_DIR / "history" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.replace(destination)
            for filename in ("comparison.csv", "test_predictions.csv", "configurations.csv",
                             "metrics.png", "confusion_matrices.png", "configurations.png", "analysis.txt"):
                result_path = config.REPORT.with_name(filename)
                if result_path.exists():
                    result_path.replace(destination.parent / result_path.name)
        for record in records:
            record["selected"] = record["configuration"] == selected
        # Candidate records travel with their selected checkpoint, avoiding stale search reports.
        bundle["search"] = records
        with atomic_output(path) as pending:
            joblib.dump(bundle, pending, compress=3)
        print(f"Selected {name} configuration {selected}: validation F1={validation['f1']:.3f}")
    search = []
    for name in config.MODELS:
        if bundle_path(name).exists():
            bundle = load_bundle(name)
            if bundle["data_fingerprint"] == splits.fingerprint:
                search.extend(bundle["search"])
    for filename in ("configurations.csv", "architecture_experiments.csv"):
        with atomic_output(config.REPORT.with_name(filename)) as pending:
            pd.DataFrame(search).to_csv(pending, index=False)


def evaluate_all(splits):
    missing = [name for name in config.MODELS if not bundle_path(name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing trained models: {', '.join(missing)}")
    rows, predictions, configurations = [], [], []
    device = runtime_device()
    for name in config.MODELS:
        bundle = load_bundle(name)
        if bundle["data_fingerprint"] != splits.fingerprint:
            raise ValueError(f"{name} was trained on a different dataset or split.")
        model = TextModel.from_bundle(bundle, device)
        import json
        configurations.append({"model": name, "configuration": bundle["configuration"],
                               "options": json.dumps(bundle["options"]),
                               "data_fingerprint": splits.fingerprint,
                               "threshold": model.threshold, "selected": True,
                               "role": "main" if name == config.FINAL_MODEL else "baseline",
                               **prefixed_metrics("validation", bundle["validation"])})
        row = {"model": name, "configuration": bundle["configuration"],
               "role": "main" if name == config.FINAL_MODEL else "baseline",
               "data_fingerprint": splits.fingerprint, "threshold": model.threshold,
               **bundle["training"], **prefixed_metrics("validation", bundle["validation"])}
        for split_name, frame in (("train", splits.train), ("validation", splits.validation), ("test", splits.test)):
            scores = model.probabilities(model.features(frame.text_norm))
            row.update(prefixed_metrics(split_name, metrics(binary_labels(frame), scores, model.threshold)))
            if split_name == "test":
                answers = prediction_frame(frame, name, scores, model.threshold)
                predictions.append(answers)
        rows.append(row)
    for path, frame in ((config.REPORT, pd.DataFrame(rows)),
                        (config.REPORT.with_name("configurations.csv"), pd.DataFrame(configurations)),
                        (config.REPORT.with_name("test_predictions.csv"), pd.concat(predictions)),
                        (config.REPORT.with_name("test_result.csv"), pd.concat(predictions))):
        with atomic_output(path) as pending:
            frame.to_csv(pending, index=False)
    print(pd.DataFrame(rows)[["model", "validation_f1", "test_accuracy", "test_precision", "test_recall", "test_f1"]].to_string(index=False))
