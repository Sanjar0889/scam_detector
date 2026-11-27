import hashlib
import json
from dataclasses import dataclass
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from . import config
from .preprocessing import make_tfidf, normalize
from .synthetic import generate_synthetic
from .utils import atomic_output

COLUMNS = ["id", "text_raw", "text_norm", "label", "scam_type", "source", "orig_label", "group_id"]
LABELS = {"legit", "scam"}
HF_SOURCE = "huggingface_sukhrobnurali"
SCAM_ACTIONS = (
    "kodni yubor", "otp", "cvv", "pin", "seed phrase", "pasport rasmini", "selfie",
    "oldindan to'la", "komissiya", "depozit", "karta raqami", "walletni ulang",
    "аккаунт", "кодни", "паспорт", "комисси", "предоплат",
)
PRESSURE_OR_MONEY = (
    "shoshilinch", "darhol", "bloklan", "faqat bugun", "g'olib", "yutdingiz",
    "kafolat", "uch baravar", "pul top", "tekin", "срочно", "выиграл", "гарант",
)


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    fingerprint: str


class MessageGroups:
    def __init__(self, size):
        self.parents = list(range(size))

    def root(self, row):
        while self.parents[row] != row:
            self.parents[row] = self.parents[self.parents[row]]
            row = self.parents[row]
        return row

    def merge(self, left, right):
        left, right = self.root(left), self.root(right)
        if left != right:
            self.parents[right] = left


def _original_messages(source_dir):
    for split, expected_hash in config.HF_SHA256.items():
        if source_dir is None:
            with urlopen(f"{config.HF_ROOT}/{split}.jsonl?download=true", timeout=60) as response:
                payload = response.read()
        else:
            payload = (source_dir / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_hash:
            raise ValueError(f"The upstream {split} data changed. Verify the source before rebuilding.")

        for index, line in enumerate(payload.splitlines()):
            record = json.loads(line)
            text, original = record["text"], record["label"]
            if not isinstance(text, str) or not text.strip():
                continue
            normalized = normalize(text)
            has_link = "<url>" in normalized
            risk = 2 * sum(marker in normalized for marker in SCAM_ACTIONS)
            risk += sum(marker in normalized for marker in PRESSURE_OR_MONEY) + has_link
            if original == "normal":
                label, scam_type = "legit", ""
            elif original == "spam" and risk >= 2:
                label, scam_type = "scam", "phishing_link" if has_link else "other"
            else:
                continue
            yield {
                "id": f"hf-{split}-{index:05d}", "text_raw": text, "label": label,
                "scam_type": scam_type, "source": HF_SOURCE, "orig_label": original, "template_id": "",
            }


def group_messages(frame):
    """Union exact, known-template and high-similarity matches before dropping rows."""
    groups = MessageGroups(len(frame))
    first = {}
    for index, row in enumerate(frame.itertuples(index=False)):
        for kind, key in (("text", row.text_norm.replace(" ", "")), ("template", row.template_id)):
            if key:
                groups.merge(index, first.setdefault((kind, key), index))

    if len(frame) > 1:
        vectorizer = make_tfidf(config.GROUP_TFIDF)
        try:
            matrix = vectorizer.fit_transform(frame["text_norm"])
        except ValueError as error:
            if "vocabulary" not in str(error).lower() and "no terms remain" not in str(error).lower():
                raise
        else:
            neighbors = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=1).fit(matrix)
            # Bound working memory while checking every in-radius neighbor.
            for start in range(0, len(frame), 256):
                matches = neighbors.radius_neighbors(
                    matrix[start:start + 256], radius=1 - config.NEAR_DUPLICATE_SIMILARITY,
                    return_distance=False,
                )
                for row, row_matches in enumerate(matches, start):
                    for match in row_matches:
                        groups.merge(row, int(match))
    return [f"g{groups.root(index):06d}" for index in range(len(frame))]


def prepare_dataset(path=config.DATASET, *, source_dir=None):
    if path.exists():
        return load_dataset(path)
    original = pd.DataFrame(_original_messages(source_dir))
    synthetic = generate_synthetic(config.SYNTHETIC_COUNT, config.SEED)
    frame = pd.concat([original, synthetic], ignore_index=True)
    frame["text_norm"] = frame["text_raw"].map(normalize)
    frame = frame.loc[frame["text_norm"].ne("")].reset_index(drop=True)
    frame["group_id"] = group_messages(frame)
    conflicting = frame.groupby("group_id")["label"].transform("nunique").gt(1)
    frame = frame.loc[~conflicting, COLUMNS].drop_duplicates("text_norm").reset_index(drop=True)
    validate_dataset(frame)
    with atomic_output(path) as pending:
        frame.to_csv(pending, index=False)
    return frame


def validate_dataset(frame):
    missing = set(COLUMNS) - set(frame)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}.")
    required = ["id", "text_raw", "text_norm", "label", "source", "group_id"]
    if frame.empty or any(frame[column].str.strip().eq("").any() for column in required):
        raise ValueError("Dataset contains no records or has blank required values.")
    if set(frame["label"]) != LABELS:
        raise ValueError("Dataset must contain both legit and scam labels.")
    if frame["id"].duplicated().any() or frame["text_norm"].duplicated().any():
        raise ValueError("Dataset contains duplicate IDs or normalized texts.")
    if not frame["text_raw"].map(normalize).equals(frame["text_norm"]):
        raise ValueError("Dataset text_norm does not match the current normalizer.")
    if frame.groupby("group_id")["label"].nunique().gt(1).any():
        raise ValueError("A dataset group contains conflicting labels.")
    hf = frame["source"].eq(HF_SOURCE)
    if not frame.loc[hf, "orig_label"].isin(["normal", "spam"]).all():
        raise ValueError("Hugging Face records must retain their original labels.")


def load_dataset(path=config.DATASET):
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset at {path}. Run --mode prepare first.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    validate_dataset(frame)
    return frame[COLUMNS]


def binary_labels(frame):
    return frame["label"].eq("scam").to_numpy(dtype=np.int64)


def split_dataset(frame):
    """Choose the closest group split with both classes in all three partitions."""
    targets = np.array([
        1 - config.TEST_FRACTION - config.VALIDATION_FRACTION,
        config.VALIDATION_FRACTION, config.TEST_FRACTION,
    ])
    labels = binary_labels(frame)
    groups = frame["group_id"].to_numpy()
    if frame["group_id"].nunique() < 3:
        raise ValueError("At least three distinct groups are required for splitting.")
    indices = np.arange(len(frame))
    scam_rate = labels.mean()
    best_score = float("inf")
    best_parts = None
    for offset in range(128):
        outer = GroupShuffleSplit(n_splits=1, test_size=config.TEST_FRACTION, random_state=config.SEED + offset)
        development, test = next(outer.split(indices, groups=groups))
        if len(set(groups[development])) < 2:
            continue
        inner = GroupShuffleSplit(
            n_splits=1, test_size=config.VALIDATION_FRACTION / (1 - config.TEST_FRACTION),
            random_state=config.SEED + 1000 + offset,
        )
        train_rel, validation_rel = next(inner.split(development, groups=groups[development]))
        candidate = development[train_rel], development[validation_rel], test
        rates = [labels[part].mean() for part in candidate]
        if any(rate in (0, 1) for rate in rates):
            continue
        score = sum(3 * abs(len(part) / len(frame) - target) + abs(rate - scam_rate)
                    for part, target, rate in zip(candidate, targets, rates, strict=True))
        if score < best_score:
            best_parts, best_score = candidate, score
    if best_parts is None:
        raise ValueError("Could not create disjoint train, validation and test sets with both classes.")
    partitions = [frame.iloc[part].reset_index(drop=True) for part in best_parts]
    digest = hashlib.sha256(f"{config.SPLIT_POLICY}:{config.SEED}".encode())
    for partition in partitions:
        digest.update(partition[COLUMNS].to_csv(index=False, lineterminator="\n").encode("utf-8"))
        digest.update(b"\x00")
    return Splits(*partitions, digest.hexdigest())
