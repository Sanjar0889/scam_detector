from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from divergence_meter.constants import DATA_DIR
from divergence_meter.utils import sha256_file, write_json

DATASET_ID = "sukhrobnurali/uzbek_spam_dataset"
SOURCE_URLS = {
    "train": "https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset/resolve/main/train.jsonl?download=true",
    "test": "https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset/resolve/main/test.jsonl?download=true",
}


def download_original(output_dir: Path, force: bool = False) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "uzbek_spam_dataset_original.csv"
    if combined_path.exists() and not force:
        return combined_path

    frames: list[pd.DataFrame] = []
    split_counts: dict[str, int] = {}
    source_hashes: dict[str, str] = {}
    for split_name, source_url in SOURCE_URLS.items():
        source_path = output_dir / f"{split_name}.jsonl"
        if force or not source_path.exists():
            urlretrieve(source_url, source_path)
        source_hashes[split_name] = sha256_file(source_path)
        source_frame = pd.read_json(source_path, lines=True)
        required = {"text", "label"}
        if not required.issubset(source_frame.columns):
            raise ValueError(f"{DATASET_ID}/{split_name} must contain {sorted(required)}")
        frame = source_frame[["text", "label"]].copy()
        frame.to_csv(output_dir / f"uzbek_spam_{split_name}_original.csv", index=False)
        frame.insert(0, "source_row", range(len(frame)))
        frame.insert(0, "hf_split", split_name)
        frames.append(frame)
        split_counts[split_name] = len(frame)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(combined_path, index=False)
    write_json(
        {
            "dataset_id": DATASET_ID,
            "rows": len(combined),
            "splits": split_counts,
            "source_urls": SOURCE_URLS,
            "source_jsonl_sha256": source_hashes,
            "columns": list(combined.columns),
            "sha256": sha256_file(combined_path),
            "note": "Original labels are preserved. The Hugging Face test split is not reused as our final test split because group-aware deduplication must happen first.",
        },
        output_dir / "original_manifest.json",
    )
    return combined_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preserve the original Hugging Face dataset")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "raw")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(download_original(args.output_dir, force=args.force))


if __name__ == "__main__":
    main()
