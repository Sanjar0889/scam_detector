import json
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src import config
from src.dataset import load_splits, binary_labels
from src.ensemble import MEMBERS, NAME, SPEC, combine, load_spec, select_main_model
from src.evaluate import metrics
from src.inference import load_bundle, predict, runtime_device
from src.model import TextModel


class EnsembleTests(unittest.TestCase):
    def test_validation_selection_and_test_artifacts(self):
        spec = load_spec()
        splits = load_splits()
        device = runtime_device()
        models = {name: TextModel.from_bundle(load_bundle(name), device) for name in MEMBERS}
        validation = {name: model.probabilities(model.features(splits.validation.text_norm)) for name, model in models.items()}
        labels = binary_labels(splits.validation)
        baseline = metrics(labels, validation[MEMBERS[1]], models[MEMBERS[1]].threshold)
        search = pd.read_csv(config.REPORT.parent / "ensemble/validation_search.csv")
        self.assertEqual(len(search), 19 * 81)
        # Verify every candidate from validation arrays only, independent of test outcomes.
        for row in search.itertuples():
            predicted = row.word_weight * validation[MEMBERS[0]] + row.char_weight * validation[MEMBERS[1]] >= row.threshold
            tp = int((predicted & (labels == 1)).sum())
            fp = int((predicted & (labels == 0)).sum())
            fn = int((~predicted & (labels == 1)).sum())
            self.assertEqual((tp, fp, fn), (row.true_positives, row.false_positives, row.false_negatives))
        feasible = search[(search.false_positives <= baseline["false_positives"]) & (search.recall >= baseline["recall"])]
        best = max((feasible if len(feasible) else search).to_dict("records"), key=lambda row: (row['f1'], -row['false_positives'], row['recall'], -abs(row['threshold']-.5), -abs(row['word_weight']-.5)))
        self.assertAlmostEqual(best['word_weight'], spec['weights'][MEMBERS[0]])
        self.assertEqual(best['threshold'], spec['threshold'])
        individual_candidates = []
        for name in config.MODELS:
            model = TextModel.from_bundle(load_bundle(name), device)
            actual_validation = metrics(labels, model.probabilities(model.features(splits.validation.text_norm)), model.threshold)
            individual_candidates.append({"model": name, **actual_validation})
        eligible = (best['f1'] > baseline['f1'] and best['false_positives'] <= baseline['false_positives'] and best['recall'] >= baseline['recall'])
        self.assertEqual(spec['eligible_against_mlp'], eligible)
        if eligible:
            individual_candidates.append({"model": NAME, **best})
        self.assertEqual(config.FINAL_MODEL, select_main_model(individual_candidates))
        self.assertEqual(config.FINAL_MODEL, select_main_model(spec['validation_model_candidates']))
        self.assertEqual(spec['adopted'], config.FINAL_MODEL == NAME)
        scores = {name: model.probabilities(model.features(splits.test.text_norm)) for name, model in models.items()}
        actual = metrics(binary_labels(splits.test), combine(scores, spec), spec['threshold'])
        for path in (config.REPORT, config.REPORT.parent / 'ensemble/comparison.csv'):
            row = pd.read_csv(path).set_index('model').loc[NAME]
            for key, value in actual.items():
                self.assertAlmostEqual(row['test_' + key], value, places=7)
        saved = pd.read_csv(config.REPORT.parent / 'ensemble/test_predictions.csv')
        np.testing.assert_allclose(saved[saved.model.eq(NAME)].score, combine(scores, spec), atol=1e-7)
        with ZipFile(config.REPORT.with_name('report.docx')) as archive:
            self.assertEqual(archive.read('word/media/image2.png'), config.REPORT.with_name('confusion_matrices.png').read_bytes())

    def test_inference_preserves_component_scores(self):
        rows = {row['model']: row for row in predict('please check this sms message.', normalized=True)}
        ensemble = rows[NAME]
        spec = load_spec()
        expected = sum(spec['weights'][name] * rows[name]['scam_probability'] for name in MEMBERS)
        self.assertAlmostEqual(expected, ensemble['scam_probability'], places=12)
        self.assertEqual(ensemble['role'], 'main' if config.FINAL_MODEL == NAME else 'experimental')
        self.assertEqual(ensemble['component_scores'], {name: rows[name]['scam_probability'] for name in MEMBERS})
        self.assertEqual(ensemble['predicted_label'], 'scam' if expected >= spec['threshold'] else 'normal')


if __name__ == '__main__':
    unittest.main()
