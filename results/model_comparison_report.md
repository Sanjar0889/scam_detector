# Actual model comparison

This report was generated only after completed experiment metrics were found.

- Best F1: **exp2_char_lr** (1.0000).
- Best scam recall: **exp1_word_lr** (1.0000).
- Best precision: **exp2_char_lr** (1.0000).
- Fastest training: **exp1_word_lr** (2.36 seconds).

Deployment choice should consider recall, false positives, inference cost, and error patterns—not F1 alone.
Inspect each experiment's `errors.csv` and `error_analysis_by_group.csv` before selecting the Telegram-bot model.
Synthetic-heavy test performance may overestimate real-world quality; the dataset limitations still apply.
