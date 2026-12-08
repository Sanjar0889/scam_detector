import os
import hashlib
import json

import joblib
import numpy as np
import torch

from . import config
from .model import TextModel

BUNDLE_VERSION = 2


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
    selection_path = config.REPORT.parent / "thresholds" / "selected_thresholds.json"
    if root.resolve() == config.MODEL_DIR.resolve() and selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selected = selection["models"][name]
        if (selection["data_fingerprint"] != bundle["data_fingerprint"] or
                selected["checkpoint_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError(f"{name}: final thresholds do not match the trained checkpoint.")
        bundle["threshold"] = selected["threshold"]
        bundle["validation"] = selected["validation"]
        bundle["role"] = "main" if name == config.FINAL_MODEL else "baseline"
    return bundle


def load_pt_bundle(path):
    """Load a trusted local PyTorch bundle, including its fitted sklearn features."""
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    if bundle.get("version") != BUNDLE_VERSION or bundle.get("name") not in config.MODELS:
        raise ValueError("Invalid PyTorch model bundle.")
    return bundle


def export_checkpoints():
    """Export complete inference bundles using torch.save; preserve joblib originals."""
    from .dataset import atomic_output

    for name in config.MODELS:
        bundle = load_bundle(name)
        if "c_values" not in bundle["options"]:
            bundle["estimator"] = {key: torch.as_tensor(value).clone()
                                   for key, value in bundle["estimator"].items()}
        bundle["source_checkpoint_sha256"] = hashlib.sha256(bundle_path(name).read_bytes()).hexdigest()
        output = config.MODEL_DIR / f"{name}.pt"
        with atomic_output(output) as pending:
            torch.save(bundle, pending)
        print(f"Exported {output}")


def predict(text, root=config.MODEL_DIR, *, normalized=False):
    """Return results for every available model saved in the local artifact directory."""
    if normalized:
        normalized_text = text.strip()
    else:
        from .dataset import load_dataset
        matches = load_dataset().loc[lambda f: f.text_raw.eq(text), "text_norm"].unique()
        if len(matches) != 1:
            raise ValueError("V2 normalizer source was not supplied. Pass v2-normalized text with --normalized (Python: normalized=True).")
        normalized_text = str(matches[0])
    if not normalized_text:
        raise ValueError("Enter a non-empty message.")
    device = runtime_device()
    results = []
    for name in config.MODELS:
        if not bundle_path(name, root).is_file():
            continue
        model = TextModel.from_bundle(load_bundle(name, root), device)
        features = model.features([normalized_text])
        score = float(model.probabilities(features)[0])
        result = {
            "model": name, "scam_probability": score,
            "role": "main" if name == config.FINAL_MODEL else "baseline",
            "threshold": model.threshold,
            "predicted_label": "scam" if score >= model.threshold else "normal",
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
    from .ensemble import MEMBERS, SPEC, load_spec, result_from_individuals
    if root.resolve() == config.MODEL_DIR.resolve() and SPEC.exists() and set(MEMBERS).issubset({row["model"] for row in results}):
        results.append(result_from_individuals(results, load_spec()))
    return results
