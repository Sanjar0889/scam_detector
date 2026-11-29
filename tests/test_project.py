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

    def test_imbalance_metrics(self):
        result = metrics(np.array([0] * 18 + [1] * 2), np.zeros(20), 0.5)
        self.assertEqual(result["accuracy"], 0.9)
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["false_negatives"], 2)


if __name__ == "__main__":
    unittest.main()
