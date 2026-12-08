import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from . import config

COLUMNS = ["id", "text_raw", "text_norm", "label", "scam_type", "source", "language",
           "template_id", "group_id", "group_size", "weight", "lookalikes_found", "split"]

@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    fingerprint: str
    policy: str = config.SPLIT_POLICY

@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)

def binary_labels(frame):
    return frame["label"].eq("scam").to_numpy(dtype=np.int64)

def load_dataset(path=None):
    frame = pd.read_csv(config.DATASET if path is None else path, dtype=str, keep_default_na=False)
    if not (set(COLUMNS) | {"split"}).issubset(frame.columns):
        raise ValueError("Missing v2 columns.")
    if not set(frame.label).issubset({"0", "1"}):
        raise ValueError("Expected binary labels.")
    frame["label"] = frame.label.map({"0": "normal", "1": "scam"})
    validate_dataset(frame)
    return frame


def validate_dataset(frame):
    weights = pd.to_numeric(frame.weight, errors="coerce").to_numpy()
    sizes = pd.to_numeric(frame.group_size, errors="coerce").to_numpy()
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Weights must be finite and positive.")
    actual_sizes = frame.groupby("group_id").id.transform("size").to_numpy()
    if not np.array_equal(sizes, actual_sizes) or not np.allclose(weights, 1 / sizes, rtol=1e-5):
        raise ValueError("Group size or inverse-group weight mismatch.")
    if not set(frame.lookalikes_found).issubset({"0", "1"}):
        raise ValueError("Invalid lookalike indicator.")
    if frame.id.duplicated().any() or frame.text_norm.str.strip().eq("").any():
        raise ValueError("Duplicate IDs or empty normalized text.")
    if frame.groupby("text_norm").label.nunique().gt(1).any():
        raise ValueError("Conflicting group labels.")
    if not set(frame.split).issubset({"train", "validation", "test"}):
        raise ValueError("Unknown split.")
    for key in ("group_id", "text_norm"):
        if frame.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"Cross-split leakage: {key}")


def split_dataset(frame):
    """Preserve supplied v2 normalized strings and split assignments."""
    validate_dataset(frame)
    parts = []
    digest = hashlib.sha256(config.SPLIT_POLICY.encode())
    for name, key in (("train", "train"), ("validation", "val"), ("test", "test")):
        part = frame.loc[frame.split.eq(name)].reset_index(drop=True)
        if part.label.value_counts().to_dict() != config.SPLIT_COUNTS[key]:
            raise ValueError(f"Unexpected class counts: {name}")
        reference = pd.read_csv(config.ROOT / "data/v2" / f"{name}.csv", dtype=str, keep_default_na=False)
        reference["label"] = reference.label.map({"0": "normal", "1": "scam"})
        if not reference.equals(part):
            raise ValueError(f"Supplied split mismatch: {name}")
        parts.append(part)
        digest.update(part.to_csv(index=False, lineterminator="\n").encode())
    return Splits(*parts, digest.hexdigest())


def prepare_dataset():
    frame = load_dataset()
    splits = split_dataset(frame)
    for name, part in zip(("train", "val", "test"), (splits.train, splits.validation, splits.test)):
        path = config.DATA_DIR / f"{name}.csv"
        if path.exists() and not pd.read_csv(path, dtype=str, keep_default_na=False).equals(part):
            raise ValueError(f"Existing split differs: {path}. Archive it before preparing again.")
        with atomic_output(path) as pending:
            part.to_csv(pending, index=False)
    print(f"Exact duplicate extras: {frame.text_raw.duplicated().sum()}; normalized duplicate extras: {frame.text_norm.duplicated().sum()}")
    return splits

def load_splits():
    expected = split_dataset(load_dataset())
    for name, part in zip(("train", "val", "test"), (expected.train, expected.validation, expected.test)):
        saved = pd.read_csv(config.DATA_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
        if not saved.equals(part):
            raise ValueError(f"{name}.csv differs from the reproducible source split.")
    return expected


def sample_weights(frame):
    """Relative inverse-group weights, normalized for comparable optimization scale."""
    values = pd.to_numeric(frame.weight).to_numpy(dtype=np.float32)
    return values / values.mean()


def prediction_frame(frame, model, scores, threshold):
    """Keep every supplied field and explicit ground truth/prediction codes."""
    result = frame.copy()
    result["gt"] = binary_labels(frame)
    result["gt_label"] = frame.label
    result["model"] = model
    result["score"] = scores
    result["threshold"] = threshold
    result["pred"] = (np.asarray(scores) >= threshold).astype(np.int64)
    result["answer"] = np.where(result.pred.eq(1), "scam", "normal")
    result["correct"] = result.pred.eq(result["gt"])
    return result
