"""Create accuracy-first support-budget and selected test summary plots."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/class_5_run2"
FIG = ROOT / "results/figures"
C = {"plum": "#81738E", "blue": "#7894A8", "rose": "#B98287", "beige": "#D8CBB8",
     "green": "#A9B9B2", "ink": "#393943", "line": "#E5DED5"}


def main():
    data = pd.read_csv(RUN / "validation_strategy_comparison.csv")
    selected = json.loads((RUN / "selected_strategy.json").read_text(encoding="utf-8"))
    test = json.loads((RUN / "selected_strategy_test_metrics.json").read_text(encoding="utf-8"))
    FIG.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", rc={
        "axes.edgecolor": C["line"], "grid.color": C["line"], "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})

    palette = {"random": C["beige"], "herding": C["plum"], "kmeans": C["blue"],
               "kcenter": C["rose"], "diversity_representation": C["green"]}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.lineplot(data=data, x="budget", y="accuracy", hue="strategy", palette=palette,
                 marker="o", linewidth=1.8, ax=ax)
    chosen = data[(data.strategy == selected["selected_strategy"]) &
                  (data.budget == selected["support_budget"])].iloc[0]
    best = data.loc[data.accuracy.idxmax()]
    ax.scatter([chosen.budget], [chosen.accuracy], s=160, marker="*", color=C["rose"],
               edgecolor="white", linewidth=1.2, zorder=5, label="Selected: Herding · 5")
    ax.axhline(best.accuracy, color=C["ink"], ls="--", lw=1.2,
               label=f"Best validation accuracy: {best.accuracy:.2%} ({best.strategy}, {int(best.budget)} supports)")
    ax.set_xlabel("Class-5 support images"); ax.set_ylabel("Validation accuracy")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("Accuracy-first support selection with a minimal-support tolerance", loc="left", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "support_selection_accuracy_by_budget.png", dpi=250, bbox_inches="tight"); plt.close(fig)

    herding = data[data.strategy == "herding"].sort_values("budget")
    fig, ax = plt.subplots(figsize=(8.5, 5)); ax2 = ax.twinx()
    l1 = ax.plot(herding.budget, herding.accuracy, color=C["plum"], marker="o", lw=2.2, label="Validation accuracy")
    l2 = ax2.plot(herding.budget, herding.class_5_recall, color=C["rose"], marker="s", lw=2, label="Class-5 recall")
    ax.scatter([5], [float(chosen.accuracy)], s=150, marker="*", color=C["beige"], edgecolor=C["ink"], zorder=6)
    ax.set_xlabel("Herding support images"); ax.set_ylabel("Validation accuracy", color=C["plum"]); ax2.set_ylabel("Class-5 recall", color=C["rose"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}")); ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("Herding: accuracy and incoming-class recall", loc="left", fontweight="bold")
    ax.legend(l1 + l2, [line.get_label() for line in l1 + l2], frameon=False, loc="best")
    fig.tight_layout(); fig.savefig(FIG / "herding_accuracy_and_class5_recall.png", dpi=250, bbox_inches="tight"); plt.close(fig)

    metrics = test["test_metrics"]
    classes = sorted(metrics["per_class"], key=int)
    recalls = [metrics["per_class"][cid]["recall"] for cid in classes]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = ax.bar(classes, recalls, color=[C["rose"] if cid == "5" else C["blue"] for cid in classes], width=.62)
    ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_xlabel("PathMNIST class"); ax.set_ylabel("Test recall")
    ax.set_title("Held-out test recall · selected Herding set of 5", loc="left", fontweight="bold")
    for bar, value in zip(bars, recalls): ax.text(bar.get_x()+bar.get_width()/2, value+.02, f"{value:.0%}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "selected_herding5_test_recall.png", dpi=250, bbox_inches="tight"); plt.close(fig)

    comparison = pd.read_csv(RUN / "herding_budget_test_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), constrained_layout=True)
    for ax, metric, title, colors in [
        (axes[0], "test_accuracy", "Held-out test accuracy", [C["blue"], C["plum"]]),
        (axes[1], "test_class_5_recall", "Held-out class-5 recall", [C["blue"], C["rose"]]),
    ]:
        bars = ax.bar(["3 supports", "5 supports"], comparison[metric], color=colors, width=.55)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        ax.set_title(title, loc="left", fontweight="bold")
        for bar, value in zip(bars, comparison[metric]):
            ax.text(bar.get_x()+bar.get_width()/2, value+.02, f"{value:.1%}", ha="center", fontsize=10)
    fig.suptitle("Herding support count · test comparison only", fontweight="bold")
    fig.savefig(FIG / "herding_3_vs_5_test_comparison.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote support selection charts to {FIG}")


if __name__ == "__main__":
    main()
