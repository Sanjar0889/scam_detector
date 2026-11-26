from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset

TOKEN_RE = re.compile(r"\w+|<url>|<num>|[^\w\s]", re.UNICODE)


class TextVocabulary:
    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self, level: str, min_frequency: int = 1, max_size: int | None = None) -> None:
        if level not in {"char", "word"}:
            raise ValueError("Vocabulary level must be 'char' or 'word'")
        self.level = level
        self.min_frequency = min_frequency
        self.max_size = max_size
        self.token_to_id = {self.PAD: 0, self.UNK: 1}

    def tokenize(self, text: str) -> list[str]:
        return list(str(text)) if self.level == "char" else TOKEN_RE.findall(str(text).casefold())

    def fit(self, texts: list[str]) -> "TextVocabulary":
        counts = Counter(token for text in texts for token in self.tokenize(text))
        items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if self.max_size is not None:
            items = items[: max(0, self.max_size - len(self.token_to_id))]
        for token, frequency in items:
            if frequency >= self.min_frequency and token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)
        return self

    def encode(self, text: str, max_length: int) -> tuple[list[int], int]:
        tokens = self.tokenize(text)[:max_length]
        ids = [self.token_to_id.get(token, 1) for token in tokens]
        length = len(ids)
        return ids + [0] * (max_length - length), length

    def __len__(self) -> int:
        return len(self.token_to_id)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"level": self.level, "min_frequency": self.min_frequency, "max_size": self.max_size, "token_to_id": self.token_to_id}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "TextVocabulary":
        payload = json.loads(path.read_text(encoding="utf-8"))
        vocabulary = cls(payload["level"], payload["min_frequency"], payload["max_size"])
        vocabulary.token_to_id = {token: int(index) for token, index in payload["token_to_id"].items()}
        return vocabulary


class SequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, texts: list[str], labels: list[int], vocabulary: TextVocabulary, max_length: int) -> None:
        encoded = [vocabulary.encode(text, max_length) for text in texts]
        self.sequences = torch.tensor([item[0] for item in encoded], dtype=torch.long)
        self.lengths = torch.tensor([item[1] for item in encoded], dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.sequences[index], self.lengths[index], self.labels[index]
