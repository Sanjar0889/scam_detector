import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

# Keep the decision threshold fixed rather than tuning another parameter on validation.
def select_threshold(labels, probabilities):
    return 0.5

def metrics(labels, probabilities, threshold):
    predicted = np.asarray(probabilities, dtype=np.float64) >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else float("nan"),
        "pr_auc": float(average_precision_score(labels, probabilities)) if np.any(np.asarray(labels) == 1) else float("nan"),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else float("nan"), "false_negative_rate": float(fn / (fn + tp)) if fn + tp else float("nan"),
    }


def prefixed_metrics(partition, values):
    return {f"{partition}_{key}": value for key, value in values.items()}
