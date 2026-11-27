import os

import joblib
import numpy as np
import torch

from . import config
from .model import TextModel
from .preprocessing import normalize

BUNDLE_VERSION = 1


def runtime_device():
    device = config.DEVICE
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(config.CPU_THREADS, os.cpu_count() or 1))
    return device


def bundle_path(name, root=config.MODEL_DIR):
    return root / f"{name}.joblib"


def load_bundle(name, root=config.MODEL_DIR):
    path = bundle_path(name, root)
    bundle = joblib.load(path)
    if bundle.get("version") != BUNDLE_VERSION or bundle.get("name") != name:
        raise ValueError(f"Invalid model bundle for {name}. Run --mode train to regenerate it.")
    return bundle


def predict(text, root=config.MODEL_DIR):
    """Return results for every available model saved in the local artifact directory."""
    normalized = normalize(text)
    if not normalized:
        raise ValueError("Enter a non-empty message.")
    device = runtime_device()
    results = []
    for name in config.MODELS:
        if not bundle_path(name, root).is_file():
            continue
        model = TextModel.from_bundle(load_bundle(name, root), device)
        features = model.features([normalized])
        score = float(model.probabilities(features)[0])
        result = {
            "model": name, "scam_probability": score,
            "predicted_label": "scam" if score >= model.threshold else "legit",
        }
        if not model.neural:
            active = features.tocoo()
            contributions = active.data * model.estimator.coef_[0, active.col]
            ranked = np.argsort(contributions)[::-1][:8]
            names = model.vectorizer.get_feature_names_out()
            result["top_features"] = [str(names[active.col[i]]) for i in ranked if contributions[i] > 0]
        results.append(result)
    if not results:
        raise FileNotFoundError("No trained models available. Run --mode train first.")
    return results
