from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_SEED = 2026
LABEL_TO_INT = {"legit": 0, "scam": 1}
INT_TO_LABEL = {value: key for key, value in LABEL_TO_INT.items()}
DATASET_COLUMNS = [
    "id",
    "text_raw",
    "text_norm",
    "label",
    "scam_type",
    "source",
    "category",
    "script",
    "group_id",
    "orig_label",
    "label_status",
    "split",
]
