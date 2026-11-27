# Divergence Meter model comparison

Training batch `existing benchmark` on split `template_grouped_v1`.

Highest test F1 1.0000 by char_tfidf_lr, char_tfidf_mlp, char_cnn.

Thresholds come from validation. Test metrics describe the held-out benchmark.

## Validation metrics

| model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| char_tfidf_lr | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| char_tfidf_mlp | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| char_cnn | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| sentence_state_lstm | 0.9938 | 0.9967 | 0.9870 | 0.9918 | 0.9991 | 0.9988 |

## Validation confusion counts and error rates

| model | TN | FP | FN | TP | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 498 | 0 | 0 | 307 | 0.0000 | 0.0000 |
| char_tfidf_lr | 498 | 0 | 0 | 307 | 0.0000 | 0.0000 |
| char_tfidf_mlp | 498 | 0 | 0 | 307 | 0.0000 | 0.0000 |
| char_cnn | 498 | 0 | 0 | 307 | 0.0000 | 0.0000 |
| sentence_state_lstm | 497 | 1 | 4 | 303 | 0.0020 | 0.0130 |

## Test metrics

| model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 0.9988 | 1.0000 | 0.9966 | 0.9983 | 1.0000 | 1.0000 |
| char_tfidf_lr | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| char_tfidf_mlp | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| char_cnn | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| sentence_state_lstm | 0.9988 | 1.0000 | 0.9966 | 0.9983 | 0.9998 | 0.9997 |

## Test confusion counts and error rates

| model | TN | FP | FN | TP | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 503 | 0 | 1 | 297 | 0.0000 | 0.0034 |
| char_tfidf_lr | 503 | 0 | 0 | 298 | 0.0000 | 0.0000 |
| char_tfidf_mlp | 503 | 0 | 0 | 298 | 0.0000 | 0.0000 |
| char_cnn | 503 | 0 | 0 | 298 | 0.0000 | 0.0000 |
| sentence_state_lstm | 503 | 0 | 1 | 297 | 0.0000 | 0.0034 |

## Training and baseline comparison

| model | Threshold | Train (s) | Selected C | Epochs | Best epoch | Best val loss | Test F1 vs word LR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 0.5000 | 0.4330 | 1.0000 | - | - | - | 0.0000 |
| char_tfidf_lr | 0.4350 | 2.2638 | 0.2500 | - | - | - | 0.0017 |
| char_tfidf_mlp | 0.1850 | 178.3857 | - | 30 | 30 | 0.0022 | 0.0017 |
| char_cnn | 0.2250 | 151.4902 | - | 23 | 18 | 0.0042 | 0.0017 |
| sentence_state_lstm | 0.4550 | 355.2803 | - | 13 | 8 | 0.0454 | 0.0000 |

The CSV also retains the two historical baseline rows separately.
