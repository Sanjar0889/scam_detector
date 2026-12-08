"""Audit every supplied column and report test errors by available metadata."""
import json

import pandas as pd

from src import config
from src.dataset import atomic_output, load_dataset, load_splits
from src.evaluate import metrics


ROLES = {
    "id": "Row identity; joins and ground-truth alignment",
    "text_raw": "Source text, normalization lookup and readable predictions",
    "text_norm": "Only model input; supplied normalization preserved",
    "label": "Training target and evaluation ground truth; never an input feature",
    "scam_type": "Per-type error audit; never input because it discloses the target",
    "source": "Real/unknown versus synthetic slice audit; not an input shortcut",
    "language": "Per-language performance audit",
    "template_id": "Template coverage and cross-split diagnostic",
    "group_id": "Similarity-group isolation across splits",
    "group_size": "Group-size consistency and weighted-training verification",
    "weight": "Inverse-group-size sample weight in LR fit and neural loss",
    "lookalikes_found": "Normalizer diagnostic and per-slice performance audit",
    "split": "Supplier's fixed train/validation/test assignment; never a feature",
}


def main():
    frame = load_dataset()
    splits = load_splits()
    rows = [{"column": column, "role": ROLES.get(column, "Preserved additional metadata"),
             "empty_rows": int(frame[column].eq("").sum()),
             "unique_values": int(frame[column].nunique())} for column in frame]
    with atomic_output(config.REPORT.parent / "column_usage.csv") as pending:
        pd.DataFrame(rows).to_csv(pending, index=False)
    summary = {"rows": len(frame), "columns": list(frame), "data_fingerprint": splits.fingerprint,
               "cross_split_groups": int(frame.groupby("group_id").split.nunique().gt(1).sum()),
               "cross_split_normalized_texts": int(frame.groupby("text_norm").split.nunique().gt(1).sum()),
               "cross_split_template_ids": int(frame.groupby("template_id").split.nunique().gt(1).sum()),
               "template_note": "Diagnostic only: template IDs are not model features or extra grouping constraints.",
               "sample_weight_policy": "Supplier inverse group size, normalized to mean 1 within each split",
               "evaluation_policy": "Unweighted message-level metrics and validation threshold/model selection",
               "splits": {name: {"rows": len(part), "groups": int(part.group_id.nunique()),
                                  "source_counts": part.source.value_counts().to_dict(),
                                  "language_counts": part.language.value_counts().to_dict()}
                          for name, part in (("train", splits.train), ("validation", splits.validation), ("test", splits.test))}}
    with atomic_output(config.REPORT.parent / "dataset_audit.json") as pending:
        pending.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    path = config.REPORT.with_name("test_predictions.csv")
    if not path.exists():
        return
    predictions = pd.read_csv(path, keep_default_na=False)
    slices = []
    for name, model_rows in predictions.groupby("model", sort=False):
        for column in ("source", "language", "scam_type", "lookalikes_found", "group_size"):
            for value, part in model_rows.groupby(column, dropna=False):
                slices.append({"model": name, "column": column, "value": value, "rows": len(part),
                               **metrics(part["gt"].to_numpy(dtype=int), part.score.to_numpy(), float(part.threshold.iloc[0]))})
    with atomic_output(config.REPORT.parent / "test_slices.csv") as pending:
        pd.DataFrame(slices).to_csv(pending, index=False)


if __name__ == "__main__":
    main()
