from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from divergence_meter.constants import RESULTS_DIR
from divergence_meter.data.text import resolve_normalizer
from divergence_meter.models.neural import CharacterCNN, SentenceStateLSTM, SparseFeatureMLP
from divergence_meter.models.vocabulary import TextVocabulary
from divergence_meter.utils import read_json, select_device


class SavedPredictor:
    def __init__(self, model_dir: Path, device: str | None = None) -> None:
        self.model_dir = model_dir
        self.manifest = read_json(model_dir / "model_manifest.json")
        self.model_type = self.manifest["model_type"]
        self.threshold = float(self.manifest["threshold"])
        self.normalizer = resolve_normalizer(self.manifest.get("normalizer", "divergence_meter.data.text.baseline_normalize"))
        self.device = device or select_device()
        self.vectorizer = None
        self.vocabulary = None
        if self.model_type in {"word_tfidf_lr", "char_tfidf_lr"}:
            self.vectorizer = joblib.load(model_dir / "vectorizer.joblib")
            self.model = joblib.load(model_dir / "model.joblib")
        else:
            checkpoint = torch.load(model_dir / "model.pt", map_location=self.device, weights_only=False)
            config = checkpoint["config"]
            if self.model_type == "char_tfidf_mlp":
                self.vectorizer = joblib.load(model_dir / "vectorizer.joblib")
                self.model = SparseFeatureMLP(len(self.vectorizer.get_feature_names_out()), config["hidden_dims"], config["dropout"])
            else:
                self.vocabulary = TextVocabulary.load(model_dir / "vocabulary.json")
                if self.model_type == "char_cnn":
                    self.model = CharacterCNN(len(self.vocabulary), config["embedding_dim"], config["channels"], config["kernel_sizes"], config["dropout"])
                elif self.model_type == "sentence_state_lstm":
                    self.model = SentenceStateLSTM(len(self.vocabulary), config["embedding_dim"], config["hidden_dim"], config["state_steps"], config["dropout"])
                else:
                    raise ValueError(f"Unknown model type: {self.model_type}")
                self.max_length = int(config["max_length"])
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.to(self.device).eval()

    def _probability(self, normalized: str) -> float:
        if self.model_type in {"word_tfidf_lr", "char_tfidf_lr"}:
            matrix = self.vectorizer.transform([normalized])
            return float(self.model.predict_proba(matrix)[0, 1])
        if self.model_type == "char_tfidf_mlp":
            matrix = self.vectorizer.transform([normalized]).toarray()
            features = torch.tensor(matrix, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                return float(torch.sigmoid(self.model(features))[0].cpu().item())
        sequence, length = self.vocabulary.encode(normalized, self.max_length)
        tokens = torch.tensor([sequence], dtype=torch.long, device=self.device)
        lengths = torch.tensor([length], dtype=torch.long, device=self.device)
        with torch.no_grad():
            return float(torch.sigmoid(self.model(tokens, lengths))[0].cpu().item())

    def _top_features(self, normalized: str, limit: int = 8) -> list[str]:
        if self.model_type not in {"word_tfidf_lr", "char_tfidf_lr"}:
            return []
        matrix = self.vectorizer.transform([normalized])
        contributions = matrix.multiply(self.model.coef_[0]).toarray()[0]
        feature_names = self.vectorizer.get_feature_names_out()
        active = np.flatnonzero(contributions > 0)
        ranked = active[np.argsort(contributions[active])[::-1]][:limit]
        return [str(feature_names[index]) for index in ranked]

    def predict(self, text: str) -> dict[str, Any]:
        normalized = self.normalizer(text)
        probability = self._probability(normalized)
        return {
            "experiment": self.model_dir.name,
            "model_type": self.model_type,
            "scam_probability": probability,
            "predicted_label": "scam" if probability >= self.threshold else "legit",
            "threshold": self.threshold,
            "top_features": self._top_features(normalized),
        }


def load_all_predictors(results_root: Path, device: str | None = None) -> list[SavedPredictor]:
    manifests = sorted(results_root.glob("exp*/model_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No trained models found under {results_root}")
    return [SavedPredictor(path.parent, device) for path in manifests]


def predict_all(text: str, predictors: list[SavedPredictor]) -> list[dict[str, Any]]:
    if not str(text).strip():
        raise ValueError("Message must not be empty")
    return [predictor.predict(str(text)) for predictor in predictors]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one or all saved Divergence Meter models")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--message")
    source.add_argument("--input-csv", type=Path)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output", type=Path, default=Path("results/inference_predictions.csv"))
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = parser.parse_args()
    predictors = load_all_predictors(args.results_root, args.device)
    if args.message is not None:
        print(json.dumps(predict_all(args.message, predictors), ensure_ascii=False, indent=2))
        return
    frame = pd.read_csv(args.input_csv, keep_default_na=False)
    if args.text_column not in frame:
        raise ValueError(f"Missing text column: {args.text_column}")
    records: list[dict[str, Any]] = []
    for row_index, text in enumerate(frame[args.text_column].astype(str)):
        for prediction in predict_all(text, predictors):
            records.append({"row_index": row_index, "text": text, **prediction, "top_features": "|".join(prediction["top_features"])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(args.output)


if __name__ == "__main__":
    main()
