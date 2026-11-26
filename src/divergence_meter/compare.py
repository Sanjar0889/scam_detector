from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "divergence_meter_matplotlib"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd
import seaborn as sns

from divergence_meter.constants import RESULTS_DIR
from divergence_meter.utils import read_json


def build_comparison(results_root: Path) -> Path:
    rows: list[dict[str, object]] = []
    for metrics_path in sorted(results_root.glob("exp*/metrics.json")):
        metrics = read_json(metrics_path)
        manifest = read_json(metrics_path.parent / "model_manifest.json")
        rows.append({"experiment": metrics_path.parent.name, "model": manifest["model_type"], **metrics})
    if not rows:
        raise FileNotFoundError("No completed experiment metrics found")
    frame = pd.DataFrame(rows)
    output = results_root / "model_comparison.csv"
    frame.to_csv(output, index=False)
    metric_columns = [column for column in ("precision", "recall", "f1", "roc_auc", "pr_auc") if column in frame]
    long = frame.melt(id_vars=["experiment"], value_vars=metric_columns, var_name="metric", value_name="score")
    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(data=long, x="experiment", y="score", hue="metric", ax=axis)
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(results_root / "model_comparison.png", dpi=160)
    plt.close(figure)
    best_f1 = frame.loc[frame["f1"].idxmax()]
    best_recall = frame.loc[frame["recall"].idxmax()]
    best_precision = frame.loc[frame["precision"].idxmax()]
    fastest = frame.loc[frame["training_time_seconds"].idxmin()] if "training_time_seconds" in frame else None
    lines = [
        "# Actual model comparison",
        "",
        "This report was generated only after completed experiment metrics were found.",
        "",
        f"- Best F1: **{best_f1['experiment']}** ({best_f1['f1']:.4f}).",
        f"- Best scam recall: **{best_recall['experiment']}** ({best_recall['recall']:.4f}).",
        f"- Best precision: **{best_precision['experiment']}** ({best_precision['precision']:.4f}).",
    ]
    if fastest is not None:
        lines.append(f"- Fastest training: **{fastest['experiment']}** ({fastest['training_time_seconds']:.2f} seconds).")
    lines.extend(
        [
            "",
            "Deployment choice should consider recall, false positives, inference cost, and error patterns—not F1 alone.",
            "Inspect each experiment's `errors.csv` and `error_analysis_by_group.csv` before selecting the Telegram-bot model.",
            "Synthetic-heavy test performance may overestimate real-world quality; the dataset limitations still apply.",
            "",
        ]
    )
    (results_root / "model_comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    print(build_comparison(args.results_root))


if __name__ == "__main__":
    main()
