"""Consistency checks for the completed final-threshold artifacts."""
import json
import unittest

import numpy as np
import pandas as pd
from docx import Document

from src import config
from src.dataset import binary_labels, load_splits
from src.evaluate import metrics
from src.inference import load_bundle, load_pt_bundle, runtime_device
from src.model import TextModel


@unittest.skipUnless((config.REPORT.parent / "report.docx").exists(), "Generate final reports first")
class FinalResultsTests(unittest.TestCase):
    def test_checkpoints_predictions_metrics_and_word_agree(self):
        splits = load_splits()
        selection = json.loads((config.REPORT.parent / "thresholds/selected_thresholds.json").read_text())
        comparison = pd.read_csv(config.REPORT).set_index("model")
        predictions = pd.read_csv(config.REPORT.with_name("test_predictions.csv"), dtype={"id": str})
        configurations = pd.read_csv(config.REPORT.with_name("configurations.csv")).set_index("model")
        threshold_comparison = pd.read_csv(config.REPORT.parent / "thresholds/comparison.csv").set_index("model")
        report = Document(config.REPORT.with_name("report.docx"))
        self.assertEqual(len(report.inline_shapes), 2)
        self.assertTrue(any("Confusion matrices: all five models" in p.text for p in report.paragraphs))
        report_rows = {row.cells[0].text: [cell.text for cell in row.cells] for row in report.tables[0].rows[1:]}
        names = {"word_tfidf_lr": "Word TF-IDF + LR", "char_tfidf_lr": "Character TF-IDF + LR",
                 "char_tfidf_mlp": "Character TF-IDF + MLP", "char_cnn": "Character CNN",
                 "sentence_state_lstm": "Sentence-State LSTM"}
        device = runtime_device()
        for name in config.MODELS:
            with self.subTest(model=name):
                original = TextModel.from_bundle(load_bundle(name), device)
                exported_bundle = load_pt_bundle(config.MODEL_DIR / f"{name}.pt")
                exported = TextModel.from_bundle(exported_bundle, device)
                threshold = selection["models"][name]["threshold"]
                self.assertEqual(exported.threshold, threshold)
                self.assertEqual(comparison.loc[name, "threshold"], threshold)
                self.assertEqual(configurations.loc[name, "threshold"], threshold)
                scores = original.probabilities(original.features(splits.test.text_norm))
                np.testing.assert_allclose(scores, exported.probabilities(exported.features(splits.test.text_norm)), atol=1e-7)
                saved = predictions[predictions.model.eq(name)]
                self.assertEqual(list(saved.id), list(splits.test.id))
                np.testing.assert_array_equal(saved["gt"], binary_labels(splits.test))
                np.testing.assert_array_equal(saved.gt_label, splits.test.label)
                np.testing.assert_array_equal(saved.pred, (scores >= threshold).astype(int))
                self.assertTrue(set(splits.test.columns).issubset(saved.columns))
                np.testing.assert_array_equal(saved.correct, saved.pred.eq(saved["gt"]))
                np.testing.assert_allclose(scores, saved.score, atol=1e-7)
                self.assertTrue(saved.threshold.eq(threshold).all())
                np.testing.assert_array_equal(saved.answer, np.where(scores >= threshold, "scam", "normal"))
                for split, frame in (("test", splits.test), ("validation", splits.validation), ("train", splits.train)):
                    probabilities = original.probabilities(original.features(frame.text_norm))
                    actual = metrics(binary_labels(frame), probabilities, threshold)
                    for key, value in actual.items():
                        self.assertAlmostEqual(comparison.loc[name, f"{split}_{key}"], value, places=7)
                        if split == "validation":
                            self.assertAlmostEqual(configurations.loc[name, f"validation_{key}"], value, places=7)
                        if split != "train":
                            self.assertAlmostEqual(threshold_comparison.loc[name, f"{split}_{key}"], value, places=7)
                cells = report_rows[names[name]]
                self.assertEqual(cells[2], f"{threshold:.2f}")
                for index, metric in enumerate(("accuracy", "precision", "recall", "f1"), 3):
                    self.assertEqual(cells[index], f"{comparison.loc[name, 'test_' + metric]:.1%}")
        self.assertEqual(comparison[comparison.role.eq("main")].index.tolist(), [config.FINAL_MODEL])
        complete = pd.read_csv(config.REPORT.with_name("test_predictions.csv"), dtype=str, keep_default_na=False)
        for name, part in complete.groupby("model", sort=False):
            pd.testing.assert_frame_equal(part[list(splits.test.columns)].reset_index(drop=True), splits.test.reset_index(drop=True))
        alias = pd.read_csv(config.REPORT.with_name("test_result.csv"), dtype={"id": str})
        pd.testing.assert_frame_equal(alias, predictions)
        for name, part in predictions.groupby("model"):
            self.assertEqual(len(part), len(splits.test))
            np.testing.assert_array_equal(part["gt"], binary_labels(splits.test))


if __name__ == "__main__":
    unittest.main()
