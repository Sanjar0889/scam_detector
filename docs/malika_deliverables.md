# Current deliverables: v2 retraining

All five models are freshly initialized and trained using supplied v2 normalized strings and fixed train/validation/test assignments. Architecture search and threshold selection use train/validation only. Actual evidence is in results/architecture_experiments.csv, results/thresholds/ and results/ensemble/.

The source has 3,000 rows, including 2,000 marked synthetic. Exact normalized duplicates and similarity groups cannot cross splits. Supplied row weights are metadata and are not used as sample weights; existing class weighting is retained. One mixed-label similarity group is allowed because exact normalized texts have consistent labels.

The v2 normalizer implementation is absent from the archive. Known raw messages resolve to supplied normalized strings; unseen input requires externally normalized v2 text.

TF-IDF/logistic regression use scikit-learn; neural models use PyTorch. The sentence-state network is a project variant. Codex/OpenAI assistance was used for code, experiments, validation and reporting.
