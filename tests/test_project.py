import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import config
from src.dataset import (
    COLUMNS, _scenario_groups, binary_labels, generate_synthetic, group_messages, load_dataset,
    split_dataset, validate_dataset,
)
from src.evaluate import metrics, select_threshold, write_comparison
from src.inference import predict, runtime_device
from src.model import TextModel
from src.preprocessing import normalize
from src.train import evaluate_all, fit_model


TEXTS = ["normal salom dostim", "regular lunch tomorrow", "buy mask now", "scam karta kodni yubor"]


class DatasetTests(unittest.TestCase):
    def test_normalization_preserves_scripts(self):
        self.assertEqual(
            normalize("  Oʻtkazma Ўтказма https://example.invalid +998 90 123 45 67 "),
            "o'tkazma ўтказма <url> <num>",
        )

    def test_generator_and_template_grouping(self):
        first = generate_synthetic(100, config.SEED)
        pd.testing.assert_frame_equal(first, generate_synthetic(100, config.SEED))
        self.assertEqual(first["label"].value_counts().to_dict(), {"legit": 55, "scam": 45})
        self.assertTrue(first["template_id"].str.startswith("russian:").any())
        fixture = pd.DataFrame({
            "text_norm": ["xabar matni", "xabar matni", "хабар матни", "dars boshlanadi"],
            "template_id": ["", "x", "x", "y"],
        })
        groups = group_messages(fixture)
        self.assertEqual(len(set(groups[:3])), 1)
        self.assertNotEqual(groups[0], groups[3])

    def test_deterministic_group_split_and_validation(self):
        frame = make_fixture()
        validate_dataset(frame)
        first = split_dataset(frame)
        second = split_dataset(frame)
        self.assertEqual(first.fingerprint, second.fingerprint)
        partitions = [first.train, first.validation, first.test]
        self.assertEqual(sum(map(len, partitions)), len(frame))
        for index, partition in enumerate(partitions):
            self.assertEqual(set(partition["label"]), {"legit", "scam"})
            for other in partitions[index + 1:]:
                self.assertTrue(set(partition["group_id"]).isdisjoint(other["group_id"]))
        with self.assertRaisesRegex(ValueError, "missing columns"):
            validate_dataset(frame.drop(columns="source"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_dataset(pd.concat([frame, frame.iloc[:1]]))

    @unittest.skipUnless(config.DATASET.is_file(), "Run --mode prepare to verify the local dataset")
    def test_local_dataset_keeps_each_template_in_one_split(self):
        frame = load_dataset()
        splits = split_dataset(frame)
        data = generate_synthetic(config.SYNTHETIC_COUNT, config.SEED)
        template_ids = data.set_index("id")["template_id"]
        occupied = set()
        for part in (splits.train, splits.validation, splits.test):
            current = set(part["id"].map(template_ids).dropna())
            self.assertTrue(occupied.isdisjoint(current))
            occupied.update(current)

    @unittest.skipUnless(config.DATASET.is_file(), "Run --mode prepare to verify the scenario split")
    def test_scenario_split_keeps_connected_groups_together(self):
        frame = load_dataset()
        groups = pd.Series(_scenario_groups(frame), index=frame["id"])
        scenario = split_dataset(frame)
        self.assertEqual(scenario.policy, "scenario_grouped_v1")
        occupied = set()
        for part in (scenario.train, scenario.validation, scenario.test):
            current = set(part["id"].map(groups))
            self.assertTrue(occupied.isdisjoint(current))
            self.assertEqual(set(part["label"]), {"legit", "scam"})
            occupied.update(current)


def make_fixture():
    rows = []
    for i in range(60):
        text = f"{TEXTS[i % 4]} number{i}"
        label = "scam" if i % 4 >= 2 else "legit"
        rows.append({
            "id": f"sample{i}", "text_raw": text, "text_norm": text, "label": label,
            "scam_type": "", "source": "fixture", "orig_label": "", "group_id": f"g{i // 2}",
        })
    return pd.DataFrame(rows, columns=COLUMNS)


class ExperimentTests(unittest.TestCase):
    def test_all_models_fit_and_reload(self):
        frame = make_fixture()
        splits = split_dataset(frame)
        device = runtime_device()
        for name, original in config.MODELS.items():
            with self.subTest(model=name):
                options = {**original, "epochs": 1, "max_features": 300}
                model, _, validation = fit_model(name, options, splits, device)
                restored = TextModel.from_bundle(model.bundle(), device)
                text = ["salom", "kodni yubor"]
                expected = model.probabilities(model.features(text))
                actual = restored.probabilities(restored.features(text))
                np.testing.assert_allclose(actual, expected, atol=1e-6)
                self.assertEqual(actual.shape, (2,))
                self.assertTrue(np.isfinite(actual).all())
                self.assertIn("f1", validation)

    def test_metrics_and_report_only_keep_current_batch(self):
        labels, probabilities = np.array([0, 1]), np.array([0.05, 0.95])
        threshold = select_threshold(labels, probabilities)
        self.assertEqual(metrics(labels, probabilities, threshold)["f1"], 1.0)
        self.assertEqual(binary_labels(make_fixture()).sum(), 30)
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "comparison.csv"
            rows = [
                {"model": name, "split_policy": config.SPLIT_POLICY, "training_batch": "old", "test_f1": 0.87}
                for name in config.MODELS
            ]
            write_comparison(rows, report)
            write_comparison([{**row, "training_batch": "new", "test_f1": 0.9} for row in rows], report)
            saved = pd.read_csv(report)
            self.assertEqual(set(saved["training_batch"]), {"new"})
            self.assertEqual(set(saved["split_policy"]), {config.SPLIT_POLICY})
            self.assertEqual(set(saved["test_f1"]), {0.9})
            self.assertEqual(saved["model"].tolist(), list(config.MODELS))

    def test_invalid_prediction_and_stale_split(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            predict("  ")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "No trained models"):
                predict("salom", Path(directory))
        splits = split_dataset(make_fixture())
        with (
            patch("src.train.bundle_path", return_value=Path(__file__)),
            patch("src.train.load_bundle", return_value={"data_fingerprint": "old"}),
            self.assertRaisesRegex(ValueError, "different dataset or split"),
        ):
            evaluate_all(splits)
