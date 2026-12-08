# Supplied dataset: column roles

All columns are parsed, preserved and exported. Additional columns are also preserved. The classifier accepts normalized message text as its inference feature; the remaining fields have distinct roles.

| Column | Use |
| --- | --- |
| id | Unique row identity, joins and GT alignment |
| text_raw | Readable prediction records and lookup of supplied normalization |
| text_norm | Text features for all five classifiers |
| label | Supervised training target and evaluation GT, never an input feature |
| scam_type | Error audit by scam category; using it as an input would disclose target information |
| source | Source-composition and error audit, including synthetic data |
| language | Per-language performance audit |
| template_id | Template coverage and overlap diagnostic; not a predictive identifier |
| group_id | Similarity-group split isolation check |
| group_size | Verified against actual group membership and inverse weights |
| weight | Inverse-group-size sample weighting for LR/neural training and neural validation loss |
| lookalikes_found | Normalization flag validation and error slice audit |
| split | Supplied train/validation/test membership, never a predictive feature |

A classifier receiving label, scam_type or split would learn information unavailable when classifying a new message. Group IDs, template IDs and source markers can also create collection shortcuts. No architecture change is needed to accept the complete schema: the loader retains it, training consumes the appropriate text/target/weights, and the audit consumes metadata.

Weights are normalized to mean 1 per split. Neural positive-class weighting uses weighted training class totals. TF-IDF and vocabulary fit training text only. Weighted neural validation loss selects the stopping epoch; architecture comparisons, thresholds, final model selection and published test metrics use unweighted message-level F1 and confusion counts. Test is excluded from fitting and tuning. The test has been inspected previously, so rerunning experiments does not create a new untouched holdout.
