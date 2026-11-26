import numpy as np

from divergence_meter.evaluation.metrics import calculate_metrics, select_threshold


def test_metrics_and_threshold():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.05, 0.25, 0.70, 0.95])
    threshold = select_threshold(labels, probabilities)
    metrics = calculate_metrics(labels, probabilities, threshold)
    assert metrics["f1"] == 1.0
    assert metrics["false_positives"] == 0.0
