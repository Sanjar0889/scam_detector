# Divergence Meter

Divergence Meter is a reproducible multilingual scam-message classifier for Uzbek, Russian, and mixed-script messages. It prepares a leakage-safe dataset, compares five models on one fixed test set, logs real experiment artifacts to MLflow, and exposes one inference interface for all trained models.

This repository implements Malika Biynazova's project area: dataset preparation support, neural models, hyperparameters, experiments, evaluation, and saved-model inference. It does not contain the Telegram bot owned by another team member.

## Current status

The full dataset pipeline was executed with seed 2026. After normalization and deduplication, `dataset_master.csv` contains 6,214 rows; 5,249 eligible rows were fixed into train/validation/test splits of 3,667/795/787 with no `group_id` overlap.

Experiments 1 and 2 were executed locally without MLflow as an end-to-end validation. Word TF-IDF + LR achieved test F1 0.9596 and recall 1.0; character TF-IDF + LR achieved 1.0 on every headline metric. The perfect character score is a warning about synthetic/template bias, not proof of real-world quality. PyTorch forward-pass tests succeeded on CPU, but experiments 3–5 have not undergone full training because those runs are materially longer. Do not describe the five-model comparison as complete until those runs finish.

## Data

The original source is [sukhrobnurali/uzbek_spam_dataset](https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset). Inspection on 26 November 2026 showed 2,000 rows: 1,800 in `train`, 200 in `test`, and two string fields: `text` and `label` (`normal`/`spam`). The downloader preserves those rows and labels unchanged under `data/raw/`.

The generator creates 5,000 unique programmatic messages with a fixed seed. It covers scam and hard-legitimate scenarios, Latin/Cyrillic/mixed script, typos, apostrophe variants, emojis, URLs, numbers, casing, and messaging tone. It uses deterministic grammars, not an LLM or paid API. That provenance is explicit in every row.

`spam` is not treated as synonymous with fraud. Original labels are preserved in `orig_label`; only high-confidence risky spam enters training as scam. Ambiguous advertising/clickbait receives `label_status=heuristic_review` and is excluded by default. See [labeling policy](docs/LABELING_POLICY.md) and [dataset card](docs/DATASET_CARD.md).

The final split is 70/15/15. The supplied team plan requires about 15% fixed test data but does not define validation data; the extra 15% validation set is needed for hyperparameters, early stopping, and threshold selection. Exact and near-duplicate messages share `group_id` and cannot cross splits.

## Experiments

All five experiments use the same CSV splits and positive class `scam`.

| ID | Model | What it tests |
| --- | --- | --- |
| 1 | Word TF-IDF + logistic regression | Interpretable word-level baseline |
| 2 | Character TF-IDF + logistic regression | Robustness to typos, apostrophes, obfuscation, and mixed writing |
| 3 | Character TF-IDF + PyTorch MLP | Nonlinear learning over sparse character features |
| 4 | Character CNN | Local character patterns learned directly from sequences |
| 5 | Sentence-State LSTM | Gated word-neighbour and global sentence-state interaction |

The PDFs do not define “S-LSTM”; the project plan says only “CNN or LSTM”. Experiment 5 therefore uses a documented Sentence-State LSTM and never calls `torch.nn.LSTM`. Read [the architecture decision](docs/S_LSTM_DECISION.md) before presenting it as a team requirement.

Every completed experiment writes configuration, metrics, ROC-AUC, PR-AUC, classification report, confusion matrix, errors, test probabilities, threshold, training time, and model artifacts under `results/exp*/`. Neural runs also save the best checkpoint and training curve.

## Setup on Windows PowerShell

Run these from the repository root. Python 3.11–3.13 is supported by the project metadata; Python 3.12 is the conservative choice if your PyTorch build does not support 3.13.

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python scripts\check_environment.py
```

For an NVIDIA GPU, install the PyTorch wheel matching the installed driver/CUDA using the official PyTorch selector before installing the remaining requirements. CPU execution remains supported.

## Build the dataset

Run each step separately:

```powershell
python scripts\download_dataset.py
python scripts\generate_synthetic.py --count 5000 --seed 2026
python scripts\prepare_dataset.py --seed 2026
```

Or run the master script:

```powershell
.\scripts\run_data_pipeline.ps1
```

Important outputs:

- `data/raw/uzbek_spam_dataset_original.csv`: untouched source rows plus source split/index.
- `data/generated/synthetic_messages.csv`: generated rows and provenance.
- `data/splits/dataset_master.csv`: all cleaned rows, including excluded/review rows.
- `data/splits/train.csv`, `validation.csv`, `test.csv`: fixed model inputs.
- `data/splits/dataset_statistics.json` and `dataset_overview.png`: audit summary.

Tahir's future normalizer can be used without changing this code:

```powershell
python scripts\prepare_dataset.py --normalizer preprocessing.normalize.normalize
```

## Train the five models

```powershell
python scripts\train_exp1_word_lr.py
python scripts\train_exp2_char_lr.py
python scripts\train_exp3_char_mlp.py
python scripts\train_exp4_char_cnn.py
python scripts\train_exp5_s_lstm.py
python scripts\compare_models.py
```

Or:

```powershell
.\scripts\run_all_experiments.ps1
```

The test set is loaded only after validation-based model/threshold selection. If a training command is interrupted, completed experiment directories remain independent.

## MLflow

Each training script logs parameters, dataset hash, split sizes, validation selection information, test metrics, plots, predictions, and model files. Start the local UI after at least one run:

```powershell
.\scripts\start_mlflow.ps1
```

Open `http://127.0.0.1:5000` and select the `divergence-meter` experiment. For a quick run without tracking, call the module directly with `--no-mlflow`, for example:

```powershell
python -m divergence_meter.experiments.classical --config configs\exp1_word_lr.json --no-mlflow
```

## Inference

All available trained experiments are loaded from `results/`.

Single message:

```powershell
python scripts\predict.py --message "Siz bank kartangizni tasdiqlashingiz kerak. Kodni yuboring."
```

CSV file with a `text` column:

```powershell
python scripts\predict.py --input-csv messages.csv --text-column text --output results\inference_predictions.csv
```

Each model returns a scam probability, its validation-selected threshold, and a class. Logistic-regression models also return positive influential n-grams. Neural explanations are intentionally left empty rather than fabricated.

## Tests and validation

```powershell
python -m compileall -q src scripts tests
python -m pytest
python -m ruff check src scripts tests
```

Tests cover normalization, deterministic synthetic generation, group isolation, metrics, and forward passes for all three neural architectures.

## Repository layout

```text
configs/                 experiment configurations
data/                    raw, generated, processed, and fixed split outputs
docs/                    dataset, labeling, and S-LSTM decisions
scripts/                 one-command entry points and PowerShell automation
src/divergence_meter/    reusable data, model, evaluation, tracking, inference code
tests/                   lightweight validation tests
results/                 generated metrics, predictions, plots, and model artifacts
```

## GitHub setup

No remote URL was supplied and this folder was not initially a Git repository. After creating an empty repository named `divergence-meter` under `Sanjar0889`, run:

```powershell
git init
git branch -M main
git add .
git status --short
git commit -m "Implement reproducible scam detection experiments"
git remote add origin https://github.com/Sanjar0889/divergence-meter.git
git push -u origin main
```

Do not commit `.env`, bot tokens, raw personal messages, `mlruns/`, trained weights, or generated data. The included `.gitignore` excludes these by default.

## Limitations

- Synthetic data can exaggerate performance; compare errors by `source` and `script`.
- Heuristic mapping of source spam is not human gold labeling.
- Character perturbation and Uzbek Cyrillic conversion are approximate.
- Test scores on this dataset do not establish production safety or probability calibration.
- A final winner must be chosen only after all five real runs complete.

The experiment log template is at `docs/EXPERIMENT_LOG_TEMPLATE.csv`. Record every material data/model change, including unsuccessful runs.
