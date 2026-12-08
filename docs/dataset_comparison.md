# Old and supplied v2 datasets

| Property | Old | New |
| --- | ---: | ---: |
| Rows | 1,000 | 3,000 |
| Scam / normal | 400 / 600 | 1,200 / 1,800 |
| Unique normalized strings | 604 | 1,404 |
| Train / validation / test | 800 / 100 / 100 | 2,100 / 450 / 450 |
| Split seed | 2026 | 42 (supplier) |
| Grouping | Exact normalized duplicates | 935 similarity groups (supplier threshold 0.9) |
| Source metadata | Absent | 2,000 synthetic; 1,000 unknown |

Both datasets contain 40% scam. There are 134 identical raw strings shared with the old published, masked CSV; this is not a count of original source overlap because the old CSV was masked. The supplier reports 2,995 unique raw strings and 1,404 unique v2 strings. The old and new unique counts use different normalizers and are not directly equivalent measures of diversity.

The manifest identifies normalize-v2.0.0 with masking, transliteration and lookalike correction. Its implementation and probe inputs are absent. Training uses text_norm exactly as supplied; it does not apply the old normalizer again. Supplied group_id and split assignments are preserved and checked for leakage. One similarity group has both classes, but identical normalized strings never have conflicting labels. Metadata weights are not used as sample weights.

All models and feature extractors are initialized from scratch. Training uses seed 2026. Architecture and threshold searches use validation only. Test metrics across these two datasets are not directly comparable because size, source composition, normalization and split policy changed. Synthetic rows and repeated normalized text limit claims about real-world accuracy.

The primary old CSV/XLSX, splits and separate source CSV copies were deleted. Previous weights/reports remain locally under .artifacts/before_v2; historical Sanjar_dataset model/report archives remain ignored. The old scripts.zip and historical test_predictions.csv copies were deleted with explicit user approval. Historical Git commits also retain the previous dataset; this update does not rewrite Git history.
