from pathlib import Path

# Project paths and local MLflow storage.
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "dataset.csv"
REPORT = ROOT / "results" / "model_comparison.csv"
REPORT_MARKDOWN = REPORT.with_suffix(".md")
ARTIFACTS = ROOT / ".artifacts"
MLFLOW_URI = f"sqlite:///{(ARTIFACTS / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "divergence-meter"
MLFLOW_UI_URL = "http://127.0.0.1:5000"

# Reproducible preparation and split. Train receives the remaining 70%.
SEED = 2026
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
SPLIT_POLICY = "template_grouped_v1"
NEAR_DUPLICATE_SIMILARITY = 0.90
SYNTHETIC_COUNT = 5000
GROUP_TFIDF = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "min_df": 2,
    "max_features": 60000,
    "sublinear_tf": False,
}

# Runtime settings. "auto" selects CUDA when available, otherwise CPU.
DEVICE = "auto"
CPU_THREADS = 4

MODELS = {
    # 1. Word TF-IDF + LR. Unigrams and bigrams retain short phrases.
    "word_tfidf_lr": {
        "analyzer": "word",
        "ngram_range": (1, 2),
        "min_df": 2,                 # Minimum number of training documents per feature.
        "max_features": 80000,
        "sublinear_tf": True,
        "c_values": (0.25, 0.5, 1.0, 2.0, 4.0),  # Larger C means weaker regularization.
        "max_iter": 2000,
        "class_weight": "balanced",
    },

    # 2. Character TF-IDF + LR. Character n-grams capture spelling variants.
    "char_tfidf_lr": {
        "analyzer": "char_wb",       # Character n-grams within word boundaries.
        "ngram_range": (3, 5),
        "min_df": 2,
        "max_features": 120000,
        "sublinear_tf": True,
        "c_values": (0.25, 0.5, 1.0, 2.0, 4.0),
        "max_iter": 2000,
        "class_weight": "balanced",
    },

    # 3. Character TF-IDF + MLP. Two fully connected hidden layers.
    "char_tfidf_mlp": {
        "analyzer": "char_wb",
        "ngram_range": (3, 5),
        "min_df": 2,
        "max_features": 40000,
        "sublinear_tf": True,
        "hidden_dims": (256, 128),
        "dropout": 0.35,
        "batch_size": 64,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,      # AdamW regularization.
        "epochs": 30,
        "patience": 5,              # Stop after this many epochs without better validation loss.
    },

    # 4. Character CNN. Each kernel detects patterns across nearby characters.
    "char_cnn": {
        "level": "char",
        "max_length": 500,          # Maximum characters per message.
        "embedding_dim": 64,
        "channels": 128,            # Number of filters per kernel size.
        "kernel_sizes": (3, 5, 7),
        "dropout": 0.35,
        "batch_size": 64,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "epochs": 30,
        "patience": 5,
    },

    # 5. Sentence-State LSTM. Word states exchange information with the sentence state.
    "sentence_state_lstm": {
        "level": "word",
        "max_length": 160,          # Maximum tokens per message.
        "embedding_dim": 96,
        "hidden_dim": 128,
        "state_steps": 4,           # Exchanges of information within one forward pass.
        "dropout": 0.35,
        "batch_size": 48,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "epochs": 30,
        "patience": 5,
    },
}

# Verify downloaded source files against the data used for the fixed benchmark.
HF_ROOT = "https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset/resolve/main"
HF_SHA256 = {
    "train": "a84c568d30a9976dddd62768d0361f122306ba7922263a7f632ef339495e02f1",
    "test": "699eab74b9eaf65865d865f12d85b2cc467807217f51e6ef683b837cb14f41ef",
}
