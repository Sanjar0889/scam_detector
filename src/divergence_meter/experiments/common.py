from __future__ import annotations

from pathlib import Path

import pandas as pd

from divergence_meter.utils import sha256_file


def load_splits(split_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    frames = tuple(pd.read_csv(split_dir / f"{name}.csv", keep_default_na=False) for name in ("train", "validation", "test"))
    train, validation, test = frames
    for name, frame in zip(("train", "validation", "test"), frames, strict=True):
        required = {"id", "text_raw", "text_norm", "label", "group_id"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{name}.csv missing {sorted(required - set(frame.columns))}")
        if set(frame["label"].unique()) - {"legit", "scam"}:
            raise ValueError(f"Unexpected label in {name}.csv")
    if set(train["group_id"]) & set(validation["group_id"]) or set(train["group_id"]) & set(test["group_id"]) or set(validation["group_id"]) & set(test["group_id"]):
        raise ValueError("Group leakage detected between splits")
    hashes = "".join(sha256_file(split_dir / f"{name}.csv") for name in ("train", "validation", "test"))
    import hashlib

    dataset_hash = hashlib.sha256(hashes.encode("ascii")).hexdigest()
    return train, validation, test, dataset_hash


def binary_labels(frame: pd.DataFrame):
    return frame["label"].eq("scam").astype(int).to_numpy()
