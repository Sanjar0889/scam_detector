import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

from src import config
from src.dataset import load_dataset, load_splits, split_dataset, prepare_dataset
from src.evaluate import metrics
from src.inference import runtime_device
from src.model import TextModel
from src.train import fit_model


class ProjectTests(unittest.TestCase):
    def test_reproducible_exact_split_without_leakage(self):
        first = load_splits()
        second = split_dataset(load_dataset())
        self.assertEqual(first.fingerprint, second.fingerprint)
        ids, groups = set(), set()
        for name, part in zip(("train", "val", "test"), (first.train, first.validation, first.test)):
            self.assertEqual(part.label.value_counts().to_dict(), config.SPLIT_COUNTS[name])
            self.assertFalse(ids & set(part.id)); ids.update(part.id)
            self.assertFalse(groups & set(part.group_id)); groups.update(part.group_id)
        self.assertEqual(len(ids), len(load_dataset()))

    def test_all_architectures_fit_reload_without_test_access(self):
        splits = load_splits()
        # A test partition that raises on access proves fitting uses train/validation only.
        class Forbidden:
            def __getitem__(self, key):
                raise AssertionError("Test data accessed during training")
        from dataclasses import replace
        splits = replace(splits, test=Forbidden())
        device = runtime_device()
        for name, original in config.MODELS.items():
            for override in original.get("configurations", ({},)):
                options = {k: v for k, v in original.items() if k != "configurations"}
                options.update(override)
                options.update(epochs=1, max_features=100)
                if "c_values" in options:
                    options["c_values"] = (1.0,)
                with self.subTest(model=name, override=override):
                    model, _, validation = fit_model(name, options, splits, device)
                    restored = TextModel.from_bundle(model.bundle(), device)
                    texts = ["salom", "kodni yuboring"]
                    expected = model.probabilities(model.features(texts))
                    np.testing.assert_allclose(expected, restored.probabilities(restored.features(texts)), atol=1e-6)
                    self.assertTrue(np.isfinite(expected).all())
                    self.assertEqual(model.threshold, 0.5)
                    self.assertIn("f1", validation)
                    if model.vectorizer is not None:
                        self.assertEqual(model.vectorizer.vocabulary_, restored.vectorizer.vocabulary_)

    def test_preparation_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(config, "DATA_DIR", Path(directory)):
                first = prepare_dataset()
                second = prepare_dataset()
                self.assertEqual(first.fingerprint, second.fingerprint)

    def test_v2_inputs_preserve_normalization_and_reject_leakage(self):
        frame = load_dataset()
        splits = load_splits()
        self.assertEqual(set(frame.text_norm), set(splits.train.text_norm) | set(splits.validation.text_norm) | set(splits.test.text_norm))
        damaged = frame.copy()
        group = damaged.group_id.value_counts().index[0]
        index = damaged.index[damaged.group_id.eq(group)][0]
        damaged.loc[index, "split"] = "test" if damaged.loc[index, "split"] == "train" else "train"
        with self.assertRaisesRegex(ValueError, "Cross-split leakage"):
            split_dataset(damaged)

    def test_unseen_raw_input_requires_v2_normalizer(self):
        from src.inference import predict
        with self.assertRaisesRegex(ValueError, "V2 normalizer source was not supplied"):
            predict("unseen raw input sentinel 888123123")

    def test_all_metadata_and_weights_survive_splitting(self):
        from src.dataset import sample_weights
        import pandas as pd
        frame = load_dataset()
        combined = pd.concat((load_splits().train, load_splits().validation, load_splits().test)).sort_values("id").reset_index(drop=True)
        pd.testing.assert_frame_equal(combined, frame.sort_values("id").reset_index(drop=True))
        self.assertEqual(len(combined.columns), 13)
        weights = sample_weights(frame)
        np.testing.assert_allclose(weights / weights.max(), 1 / frame.group_size.astype(float), rtol=1e-5)
        invalid = frame.copy()
        invalid.loc[0, "weight"] = "0"
        with self.assertRaisesRegex(ValueError, "Weights"):
            split_dataset(invalid)

    def test_neural_loss_uses_each_sample_weight(self):
        from types import SimpleNamespace
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from src.train import _loss_epoch
        logits = torch.tensor([0.0, 2.0])
        labels = torch.tensor([0.0, 1.0])
        weights = torch.tensor([1.0, 3.0])
        model = SimpleNamespace(estimator=torch.nn.Identity(), logits=lambda x: x, device="cpu")
        criterion = torch.nn.BCEWithLogitsLoss(reduction="none")
        expected = float((criterion(logits, labels) * weights).sum() / weights.sum())
        loader = DataLoader(TensorDataset(logits, labels, weights), batch_size=1)
        self.assertAlmostEqual(_loss_epoch(model, loader, criterion), expected, places=6)

    def test_imbalance_metrics(self):
        result = metrics(np.array([0] * 18 + [1] * 2), np.zeros(20), 0.5)
        self.assertEqual(result["accuracy"], 0.9)
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["false_negatives"], 2)


if __name__ == "__main__":
    unittest.main()
