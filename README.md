# Divergence Meter · scam_detector

A course project for classifying Uzbek, Russian and mixed-script messages as `legit` or `scam`. It compares five models on one fixed split and supports local message prediction.

## Run on Windows PowerShell

From the repository root, create the virtual environment once. Use your existing `.venv` if it is already set up. Run the following commands in order.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --mode prepare
.\.venv\Scripts\python.exe -u main.py --mode train
.\.venv\Scripts\python.exe main.py --mode predict --text "Iltimos, xabarni tekshiring."
.\.venv\Scripts\python.exe main.py --mode evaluate
```

`--mode all` runs preparation, training and evaluation together. In an interactive terminal, training bars show overall model progress, logistic-regression candidates, and neural-network epochs and batches.

| Mode | Action |
| --- | --- |
| `prepare` | Build the dataset if missing, validate it and print the split sizes. |
| `train` | Train five models and save one inference bundle per model. |
| `evaluate` | Evaluate the saved models on the fixed test split, print the metrics, update MLflow and refresh both reports. |
| `predict --text "…"` | Print the scam probability and label for each available model. Logistic models also list contributing features. |

To view the five runs, start MLflow from the repository root in a second terminal. Open [localhost:5000](http://127.0.0.1:5000), switch to **Model training**, select **divergence-meter** and open **Runs**. Filter on the `training_batch` tag printed in the terminal to find the five runs from your training session.

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///.artifacts/mlflow.db --host 127.0.0.1 --port 5000
```

Run the tests from the repository root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Training selects CUDA when available and uses CPU otherwise. Model bundles are saved in `.artifacts/scenario/`, and the SQLite tracking database lives in `.artifacts/`. Load bundles only from your trusted local training runs.

## Dataset and comparison

[dataset.csv](data/dataset.csv) is generated locally. The builder reads 2,000 messages from [Hugging Face](https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset) and generates 5,000 programmatic examples in memory. It checks the upstream file hashes against the version used for the project. The accepted dataset contains 5,249 messages after filtering and deduplication.

The team schema contains `id`, `text_raw`, `text_norm`, `label`, `scam_type` and `source`. The additional `orig_label` preserves the upstream `normal` or `spam` label. The `group_id` keeps related messages together. Source `normal` becomes `legit`. Source `spam` enters as `scam` only when the project risk heuristic accepts it. Ambiguous records and groups with conflicting labels are excluded. The synthetic source is marked explicitly.

Normalization harmonizes Unicode and apostrophes, masks links and long numbers, and keeps Uzbek Latin and Cyrillic in their original scripts. For example, `Oʻtkazma https://example.invalid` becomes `o'tkazma <url>`. The raw message is retained.

The scenario split uses seed 2026 and targets 70% train, 15% validation and 15% test. The current sizes are 3,672 / 746 / 831. Entire scenarios from the local generator stay together, as do existing duplicate and near-duplicate groups. Vectorizers and vocabularies are fitted on train. Hyperparameters, early stopping and probability thresholds use validation. Test metrics use the selected models and thresholds.

[scenario_comparison.md](results/scenario_comparison.md) embeds Matplotlib figures and tables for the five models. [scenario_comparison.csv](results/scenario_comparison.csv) contains the same batch in machine-readable form. The reports include train, validation and test scores, confusion counts, training time and test F1 relative to word TF-IDF + LR. The plots show test results by source and MLflow learning curves for the three neural models.

Both data sources are synthetic. The upstream examples were generated with Gemini, and four messages from that source in the test are labeled scam by our project. The scenario benchmark measures generalization to unseen generator scenarios. Evaluating real-world scam detection requires an independent, manually labeled test set. [Hugging Face dataset card](https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset)

## Models and code

Evaluation also writes [test_predictions.csv](results/test_predictions.csv). It contains every test message for all five models, with the true label in `gt`, scam probability in `score`, predicted label in `answer`, the decision threshold and a correctness flag.

1. Word TF-IDF + logistic regression uses word unigrams and bigrams.
2. Character TF-IDF + logistic regression uses character 3–5 grams.
3. Character TF-IDF + MLP learns nonlinear combinations of the same type of features.
4. Character CNN learns local patterns from character sequences.
5. Sentence-State LSTM combines neighboring word states and a global sentence state. The course requirements and the Week 1 plan give no specific S-LSTM definition, so this is the project's documented architecture choice.

Each model has its own commented settings in [config.py](src/config.py). [dataset.py](src/dataset.py) holds data preparation, the synthetic generator and splitting. [preprocessing.py](src/preprocessing.py) handles normalization and features. [model.py](src/model.py), [train.py](src/train.py), [evaluate.py](src/evaluate.py) and [inference.py](src/inference.py) implement the model workflow. `main.py` runs each mode.
