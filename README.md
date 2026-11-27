# Divergence Meter

A course project for classifying Uzbek, Russian and mixed-script messages as `legit` or `scam`. It compares five models on one fixed split and supports local message prediction.

## Run on Windows PowerShell

From the repository root, create the virtual environment once. Use your existing `.venv` if it is already set up.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --mode all
.\.venv\Scripts\python.exe main.py --mode predict --text "Iltimos, xabarni tekshiring."
```

`all` prepares or loads the dataset, trains all models, evaluates them and writes the comparison. Other modes let you run individual steps.

| Mode | Action |
| --- | --- |
| `prepare` | Build the dataset if missing, validate it and print the split sizes. |
| `train` | Train five models and save one inference bundle per model. |
| `evaluate` | Evaluate the saved models on the fixed test split and refresh the comparison. |
| `predict --text "…"` | Print the scam probability and label for each available model. Logistic models also list contributing features. |

To view the five runs in the same experiment, start MLflow from the repository root and open [localhost:5000](http://127.0.0.1:5000).

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///.artifacts/mlflow.db --host 127.0.0.1 --port 5000
```

Run the tests from the repository root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Training selects CUDA when available and uses CPU otherwise. The project writes one model bundle per architecture and the SQLite database under `.artifacts/`. Load bundles only from your trusted local training runs.

## Dataset and comparison

[dataset.csv](data/dataset.csv) is generated locally. The builder reads 2,000 messages from [Hugging Face](https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset) and generates 5,000 programmatic examples in memory. It checks the upstream file hashes against the version used for the project. The accepted dataset contains 5,249 messages after filtering and deduplication.

The team schema contains `id`, `text_raw`, `text_norm`, `label`, `scam_type` and `source`. The additional `orig_label` preserves the upstream `normal` or `spam` label. The `group_id` keeps related messages together. Source `normal` becomes `legit`. Source `spam` enters as `scam` only when the project risk heuristic accepts it. Ambiguous records and groups with conflicting labels are excluded. The synthetic source is marked explicitly.

Normalization harmonizes Unicode and apostrophes, masks links and long numbers, and keeps Uzbek Latin and Cyrillic in their original scripts. For example, `Oʻtkazma https://example.invalid` becomes `o'tkazma <url>`. The raw message is retained.

The in-memory split uses seed 2026 and targets 70% train, 15% validation and 15% test. The current sizes are 3,643 / 805 / 801. Exact matches, variants of a known synthetic template and high-similarity text matches are grouped before assigning partitions. Vectorizers and vocabularies are fitted on train. Hyperparameters, early stopping and probability thresholds use validation. Test metrics use the selected models and thresholds.

[model_comparison.csv](results/model_comparison.csv) contains validation and test metrics from the current run and retains two historical test rows marked `legacy_grouped_v0`. Use only rows marked `template_grouped_v1` when comparing the five models. The comparison reports average precision as PR-AUC and lists all four confusion counts. There are six accepted Hugging Face scam examples in the current test set. The dataset is mostly synthetic, so the scores characterize this benchmark.

## Models and code

1. Word TF-IDF + logistic regression uses word unigrams and bigrams.
2. Character TF-IDF + logistic regression uses character 3–5 grams.
3. Character TF-IDF + MLP learns nonlinear combinations of the same type of features.
4. Character CNN learns local patterns from character sequences.
5. Sentence-State LSTM combines neighboring word states and a global sentence state. The course requirements and the Week 1 plan give no specific S-LSTM definition, so this is the project's documented architecture choice.

Settings live in [config.py](src/config.py). [dataset.py](src/dataset.py) handles data and splitting, [synthetic.py](src/synthetic.py) holds the generator, and [preprocessing.py](src/preprocessing.py) handles normalization and features. [model.py](src/model.py), [train.py](src/train.py), [evaluate.py](src/evaluate.py) and [inference.py](src/inference.py) implement the model workflow. `main.py` runs each mode.
