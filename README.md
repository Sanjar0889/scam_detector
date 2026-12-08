# SMS Scam Detection - supplied v2 dataset

All five models are trained from scratch on the normalized dataset supplied in `data.zip`. Feature extractors fit train only. Architecture, individual thresholds and the optional word/character ensemble are selected using validation only. The latest measured results are in `results/comparison.csv` and `results/report.docx`.

## Data

The source is `data/v2/all_rows.csv`: 3,000 SMS, 1,200 scam and 1,800 normal. Source metadata marks 2,000 rows synthetic and 1,000 unknown. There are 1,404 unique normalized texts and 935 similarity groups. The supplied 70/15/15 split is preserved: 2,100 train, 450 validation, 450 test; split seed 42. Model initialization uses seed 2026. Exact normalized strings and similarity groups cannot cross splits. Supplier CSVs and manifest are retained unchanged. `data/train.csv`, `val.csv`, `test.csv` are checked adapters with normal/scam labels.

See [dataset comparison](docs/dataset_comparison.md) for old/new differences, limitations and deletion scope. The previous primary dataset was removed from the current tree. Historical Git commits retain it; Git history was not rewritten. Local historical archives are ignored.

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
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Individual threshold candidates are 0.3/0.4/0.5/0.6/0.7, selected by validation F1, then recall, then closeness to 0.5. The word LR/character MLP ensemble searches word weights 0.05 to 0.95 and thresholds 0.10 to 0.90. Adoption requires strictly higher validation F1 without more false positives or reduced recall than MLP. If it fails this rule, MLP remains the main model. Test is excluded from these choices.

`results/architecture_experiments.csv` records all selected and rejected architecture candidates from the fresh training run, at their original training threshold of 0.5. `results/configurations.csv` records final configurations and thresholds. The CSVs, plots, test predictions and Word report describe the same dataset fingerprint. Complete `.joblib` and `.pt` bundles are provided; load only trusted serialized artifacts.

## Inference and missing normalizer

The supplier identifies a v2 normalizer with masking, transliteration and lookalike correction but did not include its implementation. Training and evaluation use the supplied `text_norm` unchanged. For an exact known raw message, inference looks up its supplied normalization. Unseen raw input raises an error until the original normalizer is available. The local web app likewise needs that normalizer for arbitrary new raw messages.

For text already processed by the supplier's v2 normalizer:

```powershell
.\.venv\Scripts\python.exe main.py --mode predict --normalized --text "assalomu aleykum, bu nodir?"
```

Python: `predict(text, normalized=True)`. The caller is responsible for v2 normalization; this flag does not normalize text. The old `normalize()` helper remains for legacy code and is not used for v2 training or prediction.

Scores on a partly synthetic dataset do not establish accuracy on independent real SMS. New and old scores are not directly comparable because the corpus, normalization and split policy changed. Supplied sample weights are retained as metadata; existing class weighting is used. See `docs/malika_deliverables.md` for implementation and assistance disclosure.

## Fresh v2 results

| Model | Test accuracy | Scam F1 |
| --- | ---: | ---: |
| word_tfidf_lr | 95.56% | 0.9435 |
| char_tfidf_lr | 94.89% | 0.9341 |
| char_tfidf_mlp | 92.67% | 0.9032 |
| char_cnn | 94.00% | 0.9244 |
| sentence_state_lstm | 92.00% | 0.9032 |
| word_char_ensemble | 95.33% | 0.9405 |

Validation selected the ensemble with Word LR/MLP weights 90%/10% and threshold 0.62. Its test accuracy is 95.33% and F1 is 0.9405. Word LR alone has slightly higher test F1 (0.9435); the main model designation follows the frozen validation rule.
