import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from . import config
from .preprocessing import normalize

COLUMNS = ["id", "text_raw", "text_norm", "label", "group_id"]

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

def load_dataset(path=config.DATASET):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"id", "text_raw", "scam"}.issubset(frame.columns):
        raise ValueError("Source requires id, text_raw, scam columns.")
    if not set(frame.scam).issubset({"", "yes"}):
        raise ValueError("Unexpected scam label; expected blank=normal or yes=scam.")
    frame["label"] = np.where(frame.scam.eq("yes"), "scam", "normal")
    frame["text_norm"] = frame.text_raw.map(normalize)
    frame["group_id"] = frame.text_norm.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    validate_dataset(frame)
    return frame[COLUMNS]

def validate_dataset(frame):
    if not set(COLUMNS).issubset(frame):
        raise ValueError("Dataset missing columns.")
    if frame.id.duplicated().any() or frame.text_norm.eq("").any():
        raise ValueError("Duplicate IDs or empty normalized messages.")
    if not frame.text_raw.map(normalize).equals(frame.text_norm):
        raise ValueError("Normalization mismatch.")
    if frame.groupby("group_id").label.nunique().gt(1).any():
        raise ValueError("Duplicate messages have conflicting labels.")
    expected = {label: sum(counts[label] for counts in config.SPLIT_COUNTS.values())
                for label in ("normal", "scam")}
    if frame.label.value_counts().to_dict() != expected:
        raise ValueError(f"Expected dataset class totals from config: {expected}.")

def split_dataset(frame):
    """Exact class quotas with indivisible normalized-duplicate groups.

    Seeded subset-sum allocation preserves all rows, including duplicates.
    No learned vocabulary or feature statistics are used to construct groups.
    """
    rng = np.random.default_rng(config.SEED)
    parts = {key: [] for key in config.SPLIT_COUNTS}
    for label in ("scam", "normal"):
        groups = [list(group.index) for _, group in frame[frame.label.eq(label)].groupby("group_id", sort=True)]
        rng.shuffle(groups)
        for split in ("test", "val", "train"):
            target = config.SPLIT_COUNTS[split][label]
            reachable = {0: []}
            for i, group in enumerate(groups):
                for size, chosen in list(reachable.items()):
                    new_size = size + len(group)
                    if new_size <= target and new_size not in reachable:
                        reachable[new_size] = chosen + [i]
            if target not in reachable:
                raise ValueError("Cannot satisfy exact quotas without splitting duplicate groups.")
            chosen = set(reachable[target])
            parts[split].extend(index for i in chosen for index in groups[i])
            groups = [group for i, group in enumerate(groups) if i not in chosen]
        if groups:
            raise ValueError("Unallocated source rows.")
    partitions = [frame.loc[rng.permutation(parts[key]), COLUMNS].reset_index(drop=True)
                  for key in ("train", "val", "test")]
    occupied = set()
    for part in partitions:
        current = set(part.group_id)
        if occupied & current:
            raise ValueError("Duplicate leakage detected.")
        occupied.update(current)
    digest = hashlib.sha256(f"{config.SPLIT_POLICY}:{config.SEED}".encode())
    for part in partitions:
        digest.update(part.to_csv(index=False, lineterminator="\n").encode())
    return Splits(*partitions, digest.hexdigest())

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
