# SMS Scam Detection - supplied v2 dataset

All five models are trained from scratch on the normalized dataset supplied in `data.zip`. Feature extractors fit train only. Architecture, individual thresholds and the optional word/character ensemble are selected using validation only. The latest measured results are in `results/comparison.csv` and `results/report.docx`.

## Data

The source is `data/v2/all_rows.csv`: 3,000 SMS, 1,200 scam and 1,800 normal. Source metadata marks 2,000 rows synthetic and 1,000 unknown. There are 1,404 unique normalized texts and 935 similarity groups. The supplied 70/15/15 split is preserved: 2,100 train, 450 validation, 450 test; split seed 42. Model initialization uses seed 2026. Exact normalized strings and similarity groups cannot cross splits. Supplier CSVs and manifest are retained unchanged. `data/train.csv`, `val.csv`, `test.csv` are checked adapters with normal/scam labels.

All 13 supplied columns are accepted and retained in the split adapters and prediction exports. See [column roles](docs/dataset_schema.md) and `results/column_usage.csv`. LR uses sample weights in its fit; neural networks use weighted per-example BCE and weighted validation loss for early stopping. Weights are supplied inverse group sizes, rescaled to mean 1. Evaluation and threshold/model selection use ordinary message-level metrics.

## Reproduce a fresh run

Use the existing environment or install requirements. On a new clone, checkpoints and frozen selections are already present: move previous `checkpoints/` and `results/` aside before a deliberately fresh run. Preparation preserves supplied assignments; it never repartitions the dataset.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --mode prepare
.\.venv\Scripts\python.exe -u main.py --mode train
.\.venv\Scripts\python.exe threshold_experiment.py --mode tune
.\.venv\Scripts\python.exe ensemble_experiment.py --mode tune
.\.venv\Scripts\python.exe threshold_experiment.py --mode test
.\.venv\Scripts\python.exe main.py --mode evaluate
.\.venv\Scripts\python.exe main.py --mode export
.\.venv\Scripts\python.exe compare_models.py
.\.venv\Scripts\python.exe create_word_report.py
.\.venv\Scripts\python.exe audit_dataset.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Individual threshold candidates are 0.3/0.4/0.5/0.6/0.7, selected by validation F1, then recall, then closeness to 0.5. The word LR/character MLP ensemble searches word weights 0.05 to 0.95 and thresholds 0.10 to 0.90. Eligibility requires strictly higher validation F1 without more false positives or reduced recall than MLP. The main model is then selected against all five individual models by validation F1, fewer false positives, higher recall, and a preference for a single model on exact ties. Test is excluded from these choices.

`results/architecture_experiments.csv` records all selected and rejected architecture candidates from the fresh training run, at their original training threshold of 0.5. `results/configurations.csv` records final configurations and thresholds. The CSVs, plots, test predictions and Word report describe the same dataset fingerprint. Complete `.joblib` and `.pt` bundles are provided; load only trusted serialized artifacts.

## Inference and missing normalizer

The supplier identifies a v2 normalizer with masking, transliteration and lookalike correction but did not include its implementation. Training and evaluation use the supplied `text_norm` unchanged. For an exact known raw message, inference looks up its supplied normalization. Unseen raw input raises an error until the original normalizer is available. The local web app likewise needs that normalizer for arbitrary new raw messages.

For text already processed by the supplier's v2 normalizer:

```powershell
.\.venv\Scripts\python.exe main.py --mode predict --normalized --text "assalomu aleykum, bu nodir?"
```

Python: `predict(text, normalized=True)`. The caller is responsible for v2 normalization; this flag does not normalize text. No alternative normalization is silently substituted.

Scores on a partly synthetic dataset do not establish accuracy on independent real SMS. See `docs/malika_deliverables.md` for implementation details.

## Prediction files and ground truth

`results/test_result.csv` and `results/test_predictions.csv` contain one row per message and model, including every supplied column plus:

- `gt`: true binary class, 1=scam and 0=normal.
- `gt_label` and `label`: true class name.
- `pred` and `answer`: predicted binary class and class name.
- `score`, `threshold`, `model`, `correct`: the scam score, frozen decision threshold, model name and correctness.

`results/test_slices.csv` reports performance by source, language, scam type, lookalike flag and group size. `results/dataset_audit.json` records group isolation and template coverage diagnostics. `checkpoints/ensemble.json` records the entire validation selection rule, selected weights and main-model candidates; `results/ensemble/validation_search.csv` contains all 1,539 weight/threshold candidates.

## Results

| Model | Validation F1 | Test accuracy | Test F1 | Role |
| --- | ---: | ---: | ---: | --- |
| word_tfidf_lr | 0.9307 | 96.89% | 0.9611 | baseline |
| char_tfidf_lr | 0.9319 | 96.89% | 0.9611 | baseline |
| char_tfidf_mlp | 0.9136 | 94.89% | 0.9341 | baseline |
| char_cnn | 0.9421 | 96.67% | 0.9587 | main |
| sentence_state_lstm | 0.8669 | 93.11% | 0.9122 | baseline |
| word_char_ensemble | 0.9396 | 96.67% | 0.9589 | experimental |

Validation selected Character CNN (threshold 0.50) as the main model. The best word/character ensemble uses 65% Word LR and 35% MLP at threshold 0.48; validation F1 0.9396 is below CNN 0.9421, so it remains experimental. Test is a descriptive comparison: the two LR models have test F1 0.9611, while the validation-selected CNN has test F1 0.9587.
