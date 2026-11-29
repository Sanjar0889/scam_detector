# SMS Scam Detection

The final main model is a **Word TF-IDF + LR / Character TF-IDF + MLP ensemble** (80% / 20%, threshold 0.54). All five original trained models remain unchanged as baselines.
No retraining was needed to finalize the threshold results.

## Data

The user-supplied `data/AI_spreadsheet_KURISUTINA.xlsx` is retained locally and excluded from Git because it contains unmasked source text. The published UTF-8 CSV and splits mask URLs and long numbers, preserving every normalized model input and split assignment. There are 1,000 SMS: 400 scam and 600 normal. Seed 2026 fixes the 800/100/100 train/validation/test split, preserving class counts 320/480, 40/60 and 40/60. Identical normalized texts stay within one split. There are 604 unique normalized messages, so repeated rows reduce the effective sample size.

## Final thresholds

| Model | Threshold | Role |
| --- | ---: | --- |
| Word TF-IDF + LR | 0.6 | Baseline |
| Character TF-IDF + LR | 0.5 | Baseline |
| Character TF-IDF + MLP | 0.5 | Baseline |
| Character CNN | 0.4 | Baseline |
| Sentence-State LSTM | 0.3 | Baseline |
| Word + Character Ensemble | 0.54 | Main |

Candidates 0.3/0.4/0.5/0.6/0.7 were compared on validation, maximizing scam F1, then Recall, then proximity to 0.5. Test was evaluated using frozen choices. This test has already been inspected; the comparison is descriptive rather than a fresh independent confirmation.

## Results

- `results/comparison.csv`: train/validation/test metrics, thresholds and model roles.
- `results/test_predictions.csv`: final threshold-based test predictions.
- `results/configurations.csv`: the five selected architectures evaluated at their final thresholds.
- `results/metrics.png`, `confusion_matrices.png`: final test comparison.
- `results/threshold_comparison.png`: all validation threshold candidates.
- `results/architecture_experiments.csv`: actual historical architecture-search rows at threshold 0.5, including depth/width changes; distinct from final threshold results.
- `docs/malika_deliverables.md`: assigned-scope review, evidence, limitations and reuse disclosure.
- `docs/experiment_log_template.csv`: experiment-log template.
- `results/report.docx`: concise English final report.
- `results/thresholds/`: original validation search, frozen threshold choices and experiment comparison (including the historical 0.5 baseline columns).

Earlier architecture searches, fixed-0.5 reports and plots are preserved under `Sanjar_dataset/before_final_thresholds_<timestamp>/`. Legacy reports and archived experiments are local-only and excluded from Git; `results/report.docx` is the final report.

## Checkpoints and inference

All five models have complete `checkpoints/<model>.pt` bundles created with `torch.save`. Neural bundles include tensor weights; LR bundles include fitted coefficients/intercepts through their sklearn estimator. Each includes its fitted TF-IDF or vocabulary, architecture options, final threshold and data fingerprint. Existing `.joblib` checkpoints are preserved unchanged so the threshold experiment's recorded hashes remain valid.

The application loads original checkpoints and applies the verified final threshold selections. `src.inference.load_pt_bundle(path)` loads a trusted exported bundle; pass it to `TextModel.from_bundle(bundle, device)` for inference. Complete bundles contain sklearn objects and require `torch.load(..., weights_only=False)`; load only trusted local artifacts.

## Refresh final artifacts without training

Run from `D:\ai_project_spam_detector`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --mode evaluate
.\.venv\Scripts\python.exe main.py --mode export
.\.venv\Scripts\python.exe compare_models.py
.\.venv\Scripts\python.exe create_word_report.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Predict with the final thresholds (the main model is marked `role=main`):

```powershell
.\.venv\Scripts\python.exe main.py --mode predict --text "Iltimos, xabarni tekshiring."
```

`src/config.py` contains shared settings, `FINAL_MODEL`, and each model's parameters. `src/model.py` retains all five implementations. The MLP architecture search compared `[16]`, `[32]` and `[32,16]`; CNN compared filter/kernel choices and 1/2/3 sequential layers. The selected models were fixed before threshold tuning. Retraining invalidates frozen thresholds and requires a new validation threshold experiment; archive the prior threshold experiment before starting a new training cycle.

## Training commands (Malika's component)

The MLP component trains with one command (the ensemble itself only requires validation tuning):

```powershell
.\.venv\Scripts\python.exe -u main.py --mode train --model char_tfidf_mlp
```

To reproduce all five models and their configured searches:

```powershell
.\.venv\Scripts\python.exe -u main.py --mode train
.\.venv\Scripts\python.exe threshold_experiment.py --mode tune
.\.venv\Scripts\python.exe threshold_experiment.py --mode test
.\.venv\Scripts\python.exe main.py --mode evaluate
.\.venv\Scripts\python.exe main.py --mode export
.\.venv\Scripts\python.exe compare_models.py
.\.venv\Scripts\python.exe create_word_report.py
```

Starting training archives the previous results/thresholds and `.pt` exports locally before changing weights. A single-model run only repeats that model's architecture search; the other existing models remain baselines. Retune thresholds after retraining. Results can vary across software/hardware despite fixed seeds. To prepare/verify the saved dataset splits, use `python main.py --mode prepare`.

## Validation-selected ensemble

The weighted score combines Word LR probabilities (80%) and Character MLP probabilities (20%). It uses threshold **0.54**, not the individual thresholds 0.6/0.5. No models were retrained and no original checkpoint was modified.

Search used validation only: 19 positive word weights from 0.05 to 0.95 (step 0.05), character weight = 1 minus word weight, and 81 thresholds from 0.10 to 0.90 (step 0.01). To address false positives, eligible candidates could not increase validation FP or reduce Recall relative to MLP. Among eligible candidates, select maximum F1, then fewer FP, higher Recall, threshold nearest 0.5 and weight nearest 0.5. The initial unconstrained F1 optimum increased FP to 6 and was rejected before test evaluation. Both choices are recorded in the ensemble specification.

Validation: FP fell from MLP's 1 to 0, Recall remained 0.85 and F1 improved from 0.9067 to 0.9189. This met the validation adoption rule before test was evaluated. On the already-inspected test, the frozen ensemble achieved Accuracy 0.96, Precision 0.9091, Recall 1.0 and F1 0.9524 (FP=4, FN=0). MLP had FP=9/FN=1; Word LR at its selected threshold had FP=3/FN=12. Thus the ensemble improves the trade-off versus MLP, but does not produce fewer FP than Word LR alone. The test is descriptive, not independent confirmation.

Artifacts: `checkpoints/ensemble.json` (weights, threshold, adoption decision, checkpoint hashes); `results/ensemble/validation_search.csv`, `comparison.csv`, `test_predictions.csv`, `metrics.png`, and `confusion_matrices.png`. The main results and English Word report include the ensemble alongside all five original baselines. Original architecture/threshold logs retain their historical criteria.

To evaluate the already frozen ensemble, without retuning or retraining:

```powershell
.\.venv\Scripts\python.exe main.py --mode evaluate
.\.venv\Scripts\python.exe compare_models.py
.\.venv\Scripts\python.exe create_word_report.py
```

For a deliberately new validation experiment only, archive `checkpoints/ensemble.json` and `results/ensemble/` first, then run `python ensemble_experiment.py --mode tune` followed by `python ensemble_experiment.py --mode evaluate`. Do not retune against test outcomes. The CLI now returns the individual model scores plus the ensemble score, component scores, weights, threshold and final label. The ignored local web application also uses the ensemble recommendation while retaining individual cards and five-model voting; it is not published.
