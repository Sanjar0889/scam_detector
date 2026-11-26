from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "divergence_meter_matplotlib"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from divergence_meter.constants import DATASET_COLUMNS, DATA_DIR, DEFAULT_SEED
from divergence_meter.data.text import baseline_normalize, detect_script, resolve_normalizer
from divergence_meter.utils import sha256_file, write_json

SCAM_ACTIONS = (
    "kodni yubor", "otp", "cvv", "pin", "seed phrase", "pasport rasmini", "selfie",
    "oldindan to'la", "komissiya", "depozit", "karta raqami", "walletni ulang",
    "аккаунт", "кодни", "паспорт", "комисси", "предоплат",
)
PRESSURE_OR_MONEY = (
    "shoshilinch", "darhol", "bloklan", "faqat bugun", "g'olib", "yutdingiz",
    "kafolat", "uch baravar", "pul top", "tekin", "срочно", "выиграл", "гарант",
)
LINK_MARKERS = ("<url>", "http://", "https://", "www.", "t.me/")
PROMOTION_MARKERS = ("chegirma", "aksiya", "yangi filial", "obuna", "yangilik", "скидк", "акция")


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _infer_original_label(text: str, orig_label: str) -> tuple[str, str, str]:
    value = baseline_normalize(text)
    if str(orig_label).lower() == "normal":
        return "legit", "ordinary_message", "source_normal"
    action_score = sum(marker in value for marker in SCAM_ACTIONS)
    pressure_score = sum(marker in value for marker in PRESSURE_OR_MONEY)
    link_score = int(any(marker in value for marker in LINK_MARKERS))
    promo_score = int(any(marker in value for marker in PROMOTION_MARKERS))
    risk = action_score * 2 + pressure_score + link_score
    if risk >= 2:
        category = "phishing_link" if link_score else "other"
        return "scam", category, "heuristic_high_confidence"
    if promo_score or risk == 0:
        return "legit", "unsolicited_or_promotion", "heuristic_review"
    return "legit", "ambiguous_spam", "heuristic_review"


def standardize_original(path: Path) -> pd.DataFrame:
    source = pd.read_csv(path, keep_default_na=False)
    required = {"text", "label", "hf_split", "source_row"}
    if not required.issubset(source.columns):
        raise ValueError(f"Original CSV is missing columns: {sorted(required - set(source.columns))}")
    rows: list[dict[str, str]] = []
    for row in source.itertuples(index=False):
        label, category, status = _infer_original_label(str(row.text), str(row.label))
        rows.append(
            {
                "id": f"hf-{row.hf_split}-{int(row.source_row):05d}",
                "text_raw": str(row.text),
                "label": label,
                "scam_type": category if label == "scam" else "",
                "category": category,
                "source": "huggingface_sukhrobnurali",
                "script": detect_script(str(row.text)),
                "orig_label": str(row.label),
                "label_status": status,
            }
        )
    return pd.DataFrame(rows)


def _assign_groups(frame: pd.DataFrame, threshold: float) -> pd.Series:
    texts = frame["text_norm"].fillna("").astype(str).tolist()
    union_find = UnionFind(len(texts))
    exact_owner: dict[str, int] = {}
    for index, text in enumerate(texts):
        key = baseline_normalize(text).replace(" ", "")
        if key in exact_owner:
            union_find.union(index, exact_owner[key])
        else:
            exact_owner[key] = index

    if len(texts) > 1:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=60000, dtype=np.float32)
        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError as error:
            if "empty vocabulary" not in str(error).lower():
                raise
        else:
            neighbors = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=min(6, len(texts)), n_jobs=-1)
            neighbors.fit(matrix)
            distances, indices = neighbors.kneighbors(matrix)
            for row_index, (row_distances, row_neighbors) in enumerate(zip(distances, indices, strict=True)):
                for distance, neighbor_index in zip(row_distances[1:], row_neighbors[1:], strict=True):
                    if 1.0 - float(distance) >= threshold:
                        union_find.union(row_index, int(neighbor_index))

    roots = [union_find.find(index) for index in range(len(texts))]
    root_to_group: dict[int, str] = {}
    for root in roots:
        root_to_group.setdefault(root, f"grp-{len(root_to_group):06d}")
    return pd.Series([root_to_group[root] for root in roots], index=frame.index, dtype="string")


def _split_score(frame: pd.DataFrame, split: pd.Series) -> float:
    overall_rate = frame["label"].eq("scam").mean()
    target_sizes = {"train": 0.70, "validation": 0.15, "test": 0.15}
    score = 0.0
    for name, target_size in target_sizes.items():
        mask = split.eq(name)
        if not mask.any() or frame.loc[mask, "label"].nunique() < 2:
            return float("inf")
        score += abs(mask.mean() - target_size) * 3
        score += abs(frame.loc[mask, "label"].eq("scam").mean() - overall_rate)
    return float(score)


def assign_group_stratified_splits(frame: pd.DataFrame, seed: int) -> pd.Series:
    best_split: pd.Series | None = None
    best_score = float("inf")
    indices = np.arange(len(frame))
    groups = frame["group_id"].to_numpy()
    for offset in range(128):
        outer = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + offset)
        train_val_idx, test_idx = next(outer.split(indices, groups=groups))
        inner_groups = groups[train_val_idx]
        inner = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=seed + 1000 + offset)
        train_relative, validation_relative = next(inner.split(train_val_idx, groups=inner_groups))
        candidate = pd.Series("train", index=frame.index, dtype="string")
        candidate.iloc[test_idx] = "test"
        candidate.iloc[train_val_idx[validation_relative]] = "validation"
        score = _split_score(frame, candidate)
        if score < best_score:
            best_score, best_split = score, candidate
    if best_split is None or not np.isfinite(best_score):
        raise RuntimeError("Could not create group-aware splits containing both classes")
    return best_split


def _save_statistics(frame: pd.DataFrame, output_dir: Path, dataset_hash: str) -> None:
    statistics = {
        "rows": len(frame),
        "dataset_sha256": dataset_hash,
        "label_counts": frame["label"].value_counts().to_dict(),
        "split_counts": frame["split"].value_counts().to_dict(),
        "source_counts": frame["source"].value_counts().to_dict(),
        "script_counts": frame["script"].value_counts().to_dict(),
        "label_status_counts": frame["label_status"].value_counts().to_dict(),
        "groups": int(frame["group_id"].nunique()),
    }
    write_json(statistics, output_dir / "dataset_statistics.json")
    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.countplot(data=frame, x="label", hue="split", ax=axes[0])
    sns.countplot(data=frame, x="script", ax=axes[1])
    frame["source"].value_counts().plot(kind="bar", ax=axes[2], title="Sources")
    figure.tight_layout()
    figure.savefig(output_dir / "dataset_overview.png", dpi=160)
    plt.close(figure)


def prepare_dataset(
    original_path: Path,
    synthetic_path: Path,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    near_duplicate_threshold: float = 0.90,
    normalizer_path: str | None = None,
    include_review: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    original = standardize_original(original_path)
    synthetic = pd.read_csv(synthetic_path, keep_default_na=False)
    combined = pd.concat([original, synthetic], ignore_index=True, sort=False)
    combined["text_raw"] = combined["text_raw"].fillna("").astype(str)
    combined = combined.loc[combined["text_raw"].str.strip().ne("")].copy()
    normalizer = resolve_normalizer(normalizer_path)
    combined["text_norm"] = combined["text_raw"].map(normalizer)
    combined["script"] = combined.apply(lambda row: row["script"] or detect_script(row["text_raw"]), axis=1)
    combined = combined.drop_duplicates(subset=["text_norm", "label"], keep="first").reset_index(drop=True)
    combined["group_id"] = _assign_groups(combined, near_duplicate_threshold)

    conflicts = combined.groupby("group_id")["label"].nunique().gt(1)
    conflict_groups = set(conflicts[conflicts].index)
    combined.loc[combined["group_id"].isin(conflict_groups), "label_status"] = "conflict_review"
    combined["split"] = "excluded"
    eligible_statuses = {"source_normal", "heuristic_high_confidence", "synthetic_rule"}
    if include_review:
        eligible_statuses.add("heuristic_review")
    eligible_mask = combined["label_status"].isin(eligible_statuses)
    eligible = combined.loc[eligible_mask].copy().reset_index()
    eligible["assigned_split"] = assign_group_stratified_splits(eligible, seed)
    combined.loc[eligible["index"], "split"] = eligible["assigned_split"].to_numpy()

    for column in DATASET_COLUMNS:
        if column not in combined:
            combined[column] = ""
    master_path = output_dir / "dataset_master.csv"
    combined[DATASET_COLUMNS].to_csv(master_path, index=False)
    for split_name in ("train", "validation", "test"):
        combined.loc[combined["split"].eq(split_name), DATASET_COLUMNS].to_csv(output_dir / f"{split_name}.csv", index=False)

    dataset_hash = sha256_file(master_path)
    _save_statistics(combined, output_dir, dataset_hash)
    write_json(
        {
            "seed": seed,
            "split_ratio": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "near_duplicate_threshold": near_duplicate_threshold,
            "normalizer": normalizer_path or "divergence_meter.data.text.baseline_normalize",
            "include_heuristic_review": include_review,
            "excluded_rows": int(combined["split"].eq("excluded").sum()),
            "conflict_groups": len(conflict_groups),
            "dataset_sha256": dataset_hash,
        },
        output_dir / "preparation_manifest.json",
    )
    return master_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, group, validate, and split the combined dataset")
    parser.add_argument("--original", type=Path, default=DATA_DIR / "raw" / "uzbek_spam_dataset_original.csv")
    parser.add_argument("--synthetic", type=Path, default=DATA_DIR / "generated" / "synthetic_messages.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "splits")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.90)
    parser.add_argument("--normalizer", default=None, help="Optional dotted path to Tahir's normalize function")
    parser.add_argument("--include-review", action="store_true", help="Include ambiguous original spam rows")
    args = parser.parse_args()
    print(prepare_dataset(args.original, args.synthetic, args.output_dir, args.seed, args.near_duplicate_threshold, args.normalizer, args.include_review))


if __name__ == "__main__":
    main()
