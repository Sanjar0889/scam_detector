"""Frozen validation-selected soft-voting ensemble; all candidates are compared on validation."""
import hashlib
import json

import numpy as np

from . import config
from .inference import bundle_path

NAME = "word_char_ensemble"
MEMBERS = ("word_tfidf_lr", "char_tfidf_mlp")
SPEC = config.MODEL_DIR / "ensemble.json"


def optimize(labels, word_scores, char_scores):
    """Only validation arrays enter this search. Both component weights stay positive."""
    from .evaluate import metrics
    candidates = []
    for weight in np.round(np.arange(0.05, 1.0, 0.05), 2):
        scores = weight * word_scores + (1 - weight) * char_scores
        for threshold in np.round(np.arange(0.10, 0.901, 0.01), 2):
            candidates.append({"word_weight": float(weight), "char_weight": float(1 - weight),
                               "threshold": float(threshold), **metrics(labels, scores, threshold)})
    best = max(candidates, key=lambda row: (row["f1"], -row["false_positives"], row["recall"],
                                           -abs(row["threshold"] - .5), -abs(row["word_weight"] - .5)))
    return candidates, best


def load_spec():
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    for name in MEMBERS:
        digest = hashlib.sha256(bundle_path(name).read_bytes()).hexdigest()
        if digest != spec["checkpoint_sha256"][name]:
            raise ValueError("Ensemble weights refer to changed model checkpoints; retune on validation.")
    if not np.isclose(sum(spec["weights"].values()), 1):
        raise ValueError("Ensemble weights must sum to one.")
    return spec


def combine(scores, spec):
    return sum(spec["weights"][name] * scores[name] for name in MEMBERS)


def result_from_individuals(results, spec):
    scores = {row["model"]: row["scam_probability"] for row in results}
    score = float(combine(scores, spec))
    return {"model": NAME, "scam_probability": score, "threshold": spec["threshold"],
            "predicted_label": "scam" if score >= spec["threshold"] else "normal",
            "role": "main" if config.FINAL_MODEL == NAME else "experimental",
            "component_scores": {name: scores[name] for name in MEMBERS}, "weights": spec["weights"]}


def select_main_model(candidates):
    """Frozen ordering: validation F1, fewer FP, higher recall, prefer a single model on ties."""
    return max(candidates, key=lambda row: (row["f1"], -row["false_positives"], row["recall"], row["model"] != NAME))["model"]
