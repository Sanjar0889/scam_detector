# Malika Biynazova (U2310058): deliverable review

Reviewed against *KURISUTINA_week1_plan.pdf*, page 4, and the experiment/evidence requirements of *Team-Project-Guidelines_IUT-AI-Fall-2026_final-version.pdf*, pages 2–5. The PDFs are requirements references, not instructions to contact people, submit elsewhere, or change other members' work.

| Assigned item | Evidence |
| --- | --- |
| PyTorch environment works | `requirements.txt`; CPU fitting/reload checks in `tests/test_project.py` |
| Character tokenization, vocabulary, padding | `src/preprocessing.py`; character CNN data path in `src/model.py` |
| Small MLP on character n-gram features | `SparseFeatureMLP` and `TextModel` in `src/model.py`; settings in `src/config.py` |
| Train and save models | `src/train.py`; five `.joblib` originals and five complete `.pt` exports in `checkpoints/` |
| Hyperparameter experiments | `results/architecture_experiments.csv`; MLP one/two hidden layers; CNN one/two/three sequential layers and filter/kernel variants |
| Experiment-log template | `docs/experiment_log_template.csv`; dates in the exported log denote record export time, not an invented original training date |
| Evaluation | Fixed splits, validation-only threshold choices, same test for all five models; `results/comparison.csv` and `results/test_predictions.csv` |
| One-command training | `python main.py --mode train --model char_tfidf_mlp`; README explains archiving and threshold regeneration |
| Final report and figures | `results/report.docx`, including all five confusion matrices; metrics and threshold plots |

The final main model is Character TF-IDF + MLP. Other models are baselines. Its test F1 is 0.8864 with threshold 0.5; thresholds were selected on validation. Historical architecture results used a fixed 0.5 threshold and are explicitly separate from final threshold results.

Later user decisions supersede the week-one draft's proposed 15% test split, target size and dataset schema: the approved source has 1,000 rows, `normal/scam` labels, and an 80/10/10 split. No per-message `source` or `scam_type` metadata was supplied, so it is not fabricated. These are documented deviations from the early plan, not evidence that its original data targets were met.

The available code and artifacts support the implementation checks above. Original epoch-by-epoch loss histories, laboratory access, personal labeling contributions, and the historical timing of work cannot be reconstructed from these files and are not claimed as verified. One real final commit must not be presented as proof of the plan's earlier regular commits by each individual.

The Telegram bot/UI, presentation slides, Discord/eClass submission, and laboratory arrangements are other members' or team-level work. They are not present/verified in this model-component repository; this review does not certify the entire team's submission. No bot or unrelated component was added.

## Reuse and source disclosure

The final dataset was supplied by the user as `AI_spreadsheet_KURISUTINA.xlsx`; this repository does not establish how each SMS was originally collected, whether it was human-authored or generated, or consent provenance. Do not claim those facts without the data owner's records. Local raw originals are excluded from Git; published CSV text masks URLs and long numbers. Masking was verified to preserve all normalized model inputs and all split assignments, so existing weights and metrics remain valid. First-name tokens may remain; full anonymization beyond the documented masking is not claimed.

TF-IDF and logistic regression use scikit-learn; neural layers/optimization use PyTorch. The custom sentence-state network is a project variant, not a claimed reproduction of a published S-LSTM. Codex/OpenAI assistance was used for refactoring, experiments, verification, documentation and report generation. Existing project code was retained where useful. Do not present assisted or library work as entirely handwritten.
