# Divergence Meter model comparison

Training batch `a236e5bfd2d3` on split `scenario_grouped_v1`.

Highest test F1 0.8857 by word_tfidf_lr.

![Model comparison](./scenario_comparison.png)

Train classification scores are measured after fitting with the same validation-selected thresholds.
They describe fit on seen data. The validation and test scores use held-out rows.

Entire scenarios from the local template generator and all existing duplicate groups are held together.
Validation and test contain different scenarios and class proportions, so their F1 scores can differ in either direction.

The template generator and the [Gemini dataset on Hugging Face](https://huggingface.co/datasets/sukhrobnurali/uzbek_spam_dataset) both produce synthetic data. These scores describe the benchmark; real-world accuracy requires manually labeled messages.

![Train and validation loss by epoch](./scenario_comparison_loss.png)

Epoch loss is logged for the three neural models.

## Train metrics

| model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| char_tfidf_lr | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| char_tfidf_mlp | 0.9995 | 0.9987 | 1.0000 | 0.9993 | 1.0000 | 1.0000 |
| char_cnn | 0.9956 | 0.9928 | 0.9967 | 0.9947 | 1.0000 | 0.9999 |
| sentence_state_lstm | 0.9902 | 0.9933 | 0.9829 | 0.9881 | 0.9989 | 0.9988 |

## Train confusion counts and error rates

| model | TN | FP | FN | TP | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 2154 | 0 | 0 | 1518 | 0.0000 | 0.0000 |
| char_tfidf_lr | 2154 | 0 | 0 | 1518 | 0.0000 | 0.0000 |
| char_tfidf_mlp | 2152 | 2 | 0 | 1518 | 0.0009 | 0.0000 |
| char_cnn | 2143 | 11 | 5 | 1513 | 0.0051 | 0.0033 |
| sentence_state_lstm | 2144 | 10 | 26 | 1492 | 0.0046 | 0.0171 |

## Validation metrics

| model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 0.8378 | 0.5944 | 0.8810 | 0.7098 | 0.8920 | 0.5677 |
| char_tfidf_lr | 0.8552 | 0.6442 | 0.7976 | 0.7128 | 0.9218 | 0.7272 |
| char_tfidf_mlp | 0.8244 | 0.5720 | 0.8750 | 0.6918 | 0.9134 | 0.7465 |
| char_cnn | 0.7668 | 0.4899 | 0.8690 | 0.6266 | 0.8496 | 0.5402 |
| sentence_state_lstm | 0.7118 | 0.4033 | 0.5833 | 0.4769 | 0.6959 | 0.3578 |

## Validation confusion counts and error rates

| model | TN | FP | FN | TP | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 477 | 101 | 20 | 148 | 0.1747 | 0.1190 |
| char_tfidf_lr | 504 | 74 | 34 | 134 | 0.1280 | 0.2024 |
| char_tfidf_mlp | 468 | 110 | 21 | 147 | 0.1903 | 0.1250 |
| char_cnn | 426 | 152 | 22 | 146 | 0.2630 | 0.1310 |
| sentence_state_lstm | 433 | 145 | 70 | 98 | 0.2509 | 0.4167 |

## Test metrics

| model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 0.9326 | 0.9042 | 0.8680 | 0.8857 | 0.9860 | 0.9709 |
| char_tfidf_lr | 0.8929 | 0.8744 | 0.7520 | 0.8086 | 0.9603 | 0.9155 |
| char_tfidf_mlp | 0.8616 | 0.7567 | 0.7960 | 0.7758 | 0.9460 | 0.8854 |
| char_cnn | 0.8700 | 0.7500 | 0.8520 | 0.7978 | 0.9378 | 0.8675 |
| sentence_state_lstm | 0.7377 | 0.7000 | 0.2240 | 0.3394 | 0.8369 | 0.6395 |

## Test confusion counts and error rates

| model | TN | FP | FN | TP | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 558 | 23 | 33 | 217 | 0.0396 | 0.1320 |
| char_tfidf_lr | 554 | 27 | 62 | 188 | 0.0465 | 0.2480 |
| char_tfidf_mlp | 517 | 64 | 51 | 199 | 0.1102 | 0.2040 |
| char_cnn | 510 | 71 | 37 | 213 | 0.1222 | 0.1480 |
| sentence_state_lstm | 557 | 24 | 194 | 56 | 0.0413 | 0.7760 |

## Test by data source

| model | Template F1 | Template rows | Template scams | Gemini F1 | Gemini rows | Gemini scams |
| --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 0.8838 | 686 | 246 | 1.0000 | 145 | 4 |
| char_tfidf_lr | 0.8053 | 686 | 246 | 1.0000 | 145 | 4 |
| char_tfidf_mlp | 0.7723 | 686 | 246 | 1.0000 | 145 | 4 |
| char_cnn | 0.7947 | 686 | 246 | 1.0000 | 145 | 4 |
| sentence_state_lstm | 0.3292 | 686 | 246 | 0.7500 | 145 | 4 |

## Training and baseline comparison

| model | Threshold | Train (s) | Selected C | Epochs | Best epoch | Best val loss | Test F1 vs word LR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| word_tfidf_lr | 0.4900 | 0.4613 | 4.0000 | - | - | - | 0.0000 |
| char_tfidf_lr | 0.4850 | 3.3767 | 4.0000 | - | - | - | -0.0771 |
| char_tfidf_mlp | 0.3000 | 39.2535 | - | 6 | 1 | 0.3899 | -0.1099 |
| char_cnn | 0.3300 | 33.1721 | - | 6 | 1 | 0.5144 | -0.0880 |
| sentence_state_lstm | 0.7300 | 117.0342 | - | 6 | 1 | 1.1225 | -0.5463 |
