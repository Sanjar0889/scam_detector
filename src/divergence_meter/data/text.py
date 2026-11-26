from __future__ import annotations

import importlib
import re
import unicodedata
from collections.abc import Callable

URL_RE = re.compile(r"(?:https?://|www\.)\S+|t\.me/\S+", re.IGNORECASE)
NUMBER_RE = re.compile(r"(?<!\w)[+]?\d[\d\s().-]{4,}\d(?!\w)")
SPACE_RE = re.compile(r"\s+")
LATIN_RE = re.compile(r"[A-Za-zʻʼ‘’`']")
CYRILLIC_RE = re.compile(r"[А-Яа-яЁёЎўҚқҒғҲҳ]")


def baseline_normalize(text: str) -> str:
    """Leakage-safe baseline normalization; not a replacement for Tahir's normalize()."""
    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = value.translate(str.maketrans({"ʻ": "'", "ʼ": "'", "‘": "'", "’": "'", "`": "'"}))
    value = URL_RE.sub(" <url> ", value)
    value = NUMBER_RE.sub(" <num> ", value)
    return SPACE_RE.sub(" ", value).strip()


def resolve_normalizer(dotted_path: str | None = None) -> Callable[[str], str]:
    """Load a team normalizer while retaining a deterministic local fallback."""
    if not dotted_path:
        return baseline_normalize
    module_name, separator, function_name = dotted_path.rpartition(".")
    if not separator:
        raise ValueError("Normalizer must be a dotted path such as preprocessing.normalize.normalize")
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise TypeError(f"Configured normalizer is not callable: {dotted_path}")
    return function


def detect_script(text: str) -> str:
    latin = len(LATIN_RE.findall(str(text)))
    cyrillic = len(CYRILLIC_RE.findall(str(text)))
    if latin and cyrillic:
        return "mixed"
    if cyrillic:
        return "cyrillic"
    if latin:
        return "latin"
    return "other"


def stable_text_key(text: str) -> str:
    return baseline_normalize(text).replace(" ", "")
