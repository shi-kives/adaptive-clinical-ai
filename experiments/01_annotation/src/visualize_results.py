"""Generate readable class-specific Experiment 1 matrix and recall figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/01_annotation"
FIG = EXP / "results/figures"
CONFIGS = ("classes_3", "classes_7", "classes_9")
STRATEGIES = (
    "random", "diversity", "prototype_retrieval_disagreement", "margin", "ood",
)
STRATEGY_LABELS = {
    "random": "Random", "diversity": "Diversity",
    "prototype_retrieval_disagreement": "Prototype / retrieval disagreement",
    "margin": "Margin sampling", "ood": "OOD",
}
COLORS = {"ink": "#393943", "muted": "#77747A", "blue": "#7894A8", "line": "#E5DED5"}
OLD_COMPOSITES = (
    "normalized_confusion_matrices_budget_50.png",
    "normalized_confusion_matrices_budget_50_train_pool.png",
    "per_class_recall_budget_50.png",
    "per_class_recall_budget_50_train_pool.png",
)


def _load_summary(split_name: str) -> pd.DataFrame:
    path = EXP / "results" / split_name / "all_models_all_strategies_summary.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    required = {"config", "strategy", "requested_budget", "class_labels", "per_class_recall", "confusion_matrix"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame


def _budget_rows(frame: pd.DataFrame, config: str) -> pd.DataFrame:
    rows = frame[(frame["config"] == config) & (frame["requested_budget"] == 50)]
    if set(rows["strategy"]) != set(STRATEGIES):
        raise ValueError(f"Expected five strategies at budget 50 for {config}; found {rows['strategy'].tolist()}")
    return rows.set_index("strategy").loc[list(STRATEGIES)].reset_index()


def plot_confusion_matrices(frame: pd.DataFrame, config: str, split_label: str, suffix: str) -> Path:
    rows = _budget_rows(frame, config)
    labels = json.loads(rows.iloc[0]["class_labels"])
    figure, axes = plt.subplots(2, 3, figsize=(19, 12.5), constrained_layout=True)
    axes = axes.ravel()
    for ax, (_, row) in zip(axes, rows.iterrows()):
        matrix = np.asarray(json.loads(row["confusion_matrix"]), dtype=np.float64)
        if matrix.shape != (len(labels), len(labels)):
            raise ValueError(f"Confusion matrix shape {matrix.shape} mismatches labels {labels}")
        totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
        sns.heatmap(
            normalized, ax=ax, cmap=sns.light_palette(COLORS["blue"], as_cmap=True),
            vmin=0, vmax=1, square=True, cbar=False,
            annot=True, fmt=".0%", annot_kws={"fontsize": 9 if len(labels) <= 7 else 8},
            xticklabels=labels, yticklabels=labels, linewidths=.45, linecolor="white",
        )
        ax.set_title(STRATEGY_LABELS[row["strategy"]], fontsize=12, pad=10, color=COLORS["ink"])
        ax.set_xlabel("Predicted class", fontsize=10)
        ax.set_ylabel("True class", fontsize=10)
        ax.tick_params(axis="both", labelsize=9, length=0)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    axes[-1].axis("off")
    figure.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=sns.light_palette(COLORS["blue"], as_cmap=True)),
        ax=axes.tolist(), label="Share of true-class cases", shrink=.78, pad=.025,
    )
    figure.suptitle(
        f"{config.replace('_', ' ').title()} · normalized confusion matrices · budget 50 · {split_label}",
        fontsize=17, fontweight="bold", color=COLORS["ink"],
    )
    output = FIG / f"normalized_confusion_matrices_budget_50_{suffix}_{config}.png"
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_per_class_recall(frame: pd.DataFrame, config: str, split_label: str, suffix: str) -> Path:
    rows = _budget_rows(frame, config)
    labels = json.loads(rows.iloc[0]["class_labels"])
    values = []
    for _, row in rows.iterrows():
        recalls = json.loads(row["per_class_recall"])
        values.append([recalls.get(str(class_id), recalls.get(class_id)) for class_id in labels])
    heat = pd.DataFrame(values, index=[STRATEGY_LABELS[s] for s in STRATEGIES],
                        columns=[f"Class {class_id}" for class_id in labels], dtype=float)
    width = max(11, 1.15 * len(labels) + 5)
    figure, ax = plt.subplots(figsize=(width, 5.7), constrained_layout=True)
    sns.heatmap(
        heat, ax=ax, cmap=sns.light_palette(COLORS["blue"], as_cmap=True), vmin=0, vmax=1,
        annot=True, fmt=".0%", annot_kws={"fontsize": 10 if len(labels) < 8 else 9},
        linewidths=.55, linecolor="white", cbar_kws={"label": "Recall"},
    )
    ax.set_title(f"Per-class recall · budget 50 · {config.replace('_', ' ')} · {split_label}",
                 loc="left", fontsize=15, fontweight="bold", color=COLORS["ink"], pad=14)
    ax.set_xlabel("Ground-truth class", fontsize=11)
    ax.set_ylabel("Deferral strategy", fontsize=11)
    ax.tick_params(axis="both", labelsize=10, length=0)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    output = FIG / f"per_class_recall_budget_50_{suffix}_{config}.png"
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)
    return output


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0,
                  rc={"axes.edgecolor": COLORS["line"], "grid.color": COLORS["line"],
                      "figure.facecolor": "white", "axes.facecolor": "white"})
    outputs = []
    for split_name, label, suffix in (
        ("deferral", "sampled test set", "test"),
        ("deferral_train_pool", "train-pool evaluation", "train_pool"),
    ):
        summary = _load_summary(split_name)
        for config in CONFIGS:
            outputs.append(plot_confusion_matrices(summary, config, label, suffix))
            outputs.append(plot_per_class_recall(summary, config, label, suffix))
    # Remove the old squeezed aggregate versions after all 12 replacements exist.
    expected = 12
    if len(outputs) != expected or not all(path.is_file() for path in outputs):
        raise RuntimeError("Class-specific figure generation did not complete")
    for name in OLD_COMPOSITES:
        (FIG / name).unlink(missing_ok=True)
    print("Saved class-specific figures:")
    print("\n".join(str(path) for path in outputs))


if __name__ == "__main__":
    main()
