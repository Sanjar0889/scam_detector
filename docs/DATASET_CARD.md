# Divergence Meter dataset card

## Source and intended use

The pipeline starts from `sukhrobnurali/uzbek_spam_dataset` on Hugging Face (2,000 rows: 1,800 train and 200 test at inspection time) and approximately 5,000 reproducibly generated messages. It is intended only for a student scam-message classification experiment and local demonstration.

## Schema

| Column | Meaning |
| --- | --- |
| `id` | Stable source-specific row identifier |
| `text_raw` | Original message, never normalized in place |
| `text_norm` | Text passed through the configured normalizer |
| `label` | `legit` or `scam` |
| `scam_type` | Scam subtype; empty for legitimate rows |
| `source` | Hugging Face or programmatic synthetic provenance |
| `category` | Broader message scenario |
| `script` | Latin, Cyrillic, mixed, or other |
| `group_id` | Exact/near-duplicate leakage group |
| `orig_label` | Source label, when available |
| `label_status` | How the target label was obtained |
| `split` | train, validation, test, or excluded |

## Split

The PDFs require a fixed test set of about 15%. Because hyperparameter selection also needs isolated data, the project uses 70% train, 15% validation, and 15% test. Split candidates are sampled at group level and the candidate closest to the global class distribution is selected. Test data is never used for fitting vectorizers, training, early stopping, threshold selection, or hyperparameter tuning.

## Limitations

- Most generated data is synthetic and may contain detectable generator style.
- Original `spam` is not equivalent to fraud; ambiguous examples require human review.
- Programmatic Cyrillic conversion is approximate rather than linguistically complete.
- The dataset does not establish real-world calibration or safety.
- Performance should be reported separately by source and script to expose bias.
