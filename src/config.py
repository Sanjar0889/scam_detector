from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "dataset.csv"
REPORT = ROOT / "results" / "model_comparison.csv"
ARTIFACTS = ROOT / ".artifacts"
MLFLOW_URI = f"sqlite:///{(ARTIFACTS / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "divergence-meter"
SEED = 2026
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
SPLIT_POLICY = "template_grouped_v1"
NEAR_DUPLICATE_SIMILARITY = 0.90
DEVICE = "auto"
CPU_THREADS = 4
SYNTHETIC_COUNT = 5000

TFIDF = {"min_df": 2, "sublinear_tf": True}
GROUP_TFIDF = {**TFIDF, "analyzer": "char_wb", "ngram_range": (3, 5), "max_features": 60000,
               "sublinear_tf": False}
LR = {"c_values": (0.25, 0.5, 1.0, 2.0, 4.0), "max_iter": 2000, "class_weight": "balanced"}
NEURAL = {"epochs": 30, "patience": 5, "learning_rate": 0.001, "weight_decay": 0.0001, "dropout": 0.35}
MODELS = {
    "word_tfidf_lr": {**TFIDF, **LR, "analyzer": "word", "ngram_range": (1, 2), "max_features": 80000},
    "char_tfidf_lr": {**TFIDF, **LR, "analyzer": "char_wb", "ngram_range": (3, 5), "max_features": 120000},
    "char_tfidf_mlp": {
        **TFIDF, **NEURAL, "analyzer": "char_wb", "ngram_range": (3, 5),
        "max_features": 40000, "hidden_dims": (256, 128), "batch_size": 64,
    },
    "char_cnn": {
        **NEURAL, "level": "char", "max_length": 500, "embedding_dim": 64,
        "channels": 128, "kernel_sizes": (3, 5, 7), "batch_size": 64,
    },
    "sentence_state_lstm": {
        **NEURAL, "level": "word", "max_length": 160, "embedding_dim": 96,
        "hidden_dim": 128, "state_steps": 4, "batch_size": 48,
    },
}

HF_ROOT = "https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset/resolve/main"
HF_SHA256 = {
    "train": "a84c568d30a9976dddd62768d0361f122306ba7922263a7f632ef339495e02f1",
    "test": "699eab74b9eaf65865d865f12d85b2cc467807217f51e6ef683b837cb14f41ef",
}
