"""Regenerate muted-tone charts for the current 2,000-image OSR run."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/open_set_sample_classes_7_seed42_2000"
DATA = ROOT / "data"
FIG = ROOT / "results/figures"
STAKE = ROOT / "results/stakeholder_charts"
C = {"plum": "#81738E", "beige": "#D8CBB8", "blue": "#7894A8", "rose": "#B98287",
     "ink": "#393943", "muted": "#77747A", "line": "#E5DED5"}


def main():
    decisions = pd.read_csv(RUN / "test_decisions_label_free.csv")
    targets = pd.read_csv(DATA / "test_targets_classes_3_6_known_5_8_unknown_2000_seed42.csv")
    scored = decisions.merge(targets, on=["sample_id", "sample_index"], validate="one_to_one")
    policy = json.loads((RUN / "calibrated_policy.json").read_text(encoding="utf-8"))
    metrics = json.loads((RUN / "sample_metrics.json").read_text(encoding="utf-8"))
    FIG.mkdir(parents=True, exist_ok=True)
    STAKE.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", rc={
        "axes.edgecolor": C["line"], "grid.color": C["line"], "text.color": C["ink"],
        "axes.labelcolor": C["ink"], "xtick.color": C["muted"], "ytick.color": C["ink"],
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
        "axes.facecolor": "white"})
    known = scored.class_id.isin([3, 6])
    unknown = scored.class_id.isin([5, 8])
    accepted = scored.decision.eq("ACCEPT")

    val_n = policy["validation_accept_count"]
    val_errors = round(policy["validation_accepted_error"] * val_n)
    accepted_n = int(accepted.sum())
    accepted_errors = int((accepted & (scored.model_prediction != scored.class_id)).sum())
    rates = [val_errors / val_n, accepted_errors / accepted_n]

    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    bars = ax.bar(["Validation · known only", "Test · mixed known/held out"], rates,
                  color=[C["blue"], C["rose"]], width=.56)
    for bar, rate, errors, total in zip(bars, rates, [val_errors, accepted_errors], [val_n, accepted_n]):
        ax.text(bar.get_x() + bar.get_width()/2, rate + .012,
                f"{rate:.1%}  ({errors}/{total} errors)", ha="center", fontsize=10, fontweight="bold")
    ax.axhline(.05, color=C["plum"], ls="--", lw=1.4, label="5% validation target")
    ax.set_ylim(0, max(.22, max(rates) + .08))
    ax.set_ylabel("Error among accepted predictions")
    ax.set_title("Validation error cap did not guarantee test performance", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "01_validation_vs_open_set_error.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    order = [3, 5, 6, 8]
    class_names = ["3 · known", "5 · held out", "6 · known", "8 · held out"]
    counts = pd.crosstab(scored.class_id, scored.decision).reindex(order, fill_value=0).reindex(
        columns=["ACCEPT", "REVIEW", "DEFER"], fill_value=0)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    left = np.zeros(4)
    action_colors = {"ACCEPT": C["blue"], "REVIEW": C["beige"], "DEFER": C["rose"]}
    for action, color in action_colors.items():
        values = counts[action].to_numpy()
        ax.barh(np.arange(4), values, left=left, color=color, label=action, height=.62)
        for i, (start, value) in enumerate(zip(left, values)):
            if value > 15:
                ax.text(start + value/2, i, str(value), ha="center", va="center",
                        color="white" if action != "REVIEW" else C["ink"], fontweight="bold")
        left += values
    ax.set_yticks(np.arange(4), class_names)
    ax.invert_yaxis()
    ax.set_xlim(0, 540)
    ax.set_xlabel("Images (500 per class)")
    ax.set_title("OSR-triggered and uncertainty-based actions by class", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "02_actions_by_class.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    truth_unknown = unknown.to_numpy()
    pred_unknown = scored.osr_prediction.eq("UNKNOWN").to_numpy()
    cm = confusion_matrix(truth_unknown, pred_unknown, labels=[False, True])
    fig, ax = plt.subplots(figsize=(6.5, 5.3))
    sns.heatmap(cm, annot=True, fmt="d", cmap=sns.light_palette(C["blue"], as_cmap=True), cbar=False,
                linewidths=1, linecolor="white", xticklabels=["KNOWN", "UNKNOWN"],
                yticklabels=["Known 3/6", "Held out 5/8"], ax=ax,
                annot_kws={"fontsize": 14, "fontweight": "bold"})
    ax.set(xlabel="OSR prediction", ylabel="True group")
    ax.set_title("Prototype-distance OSR confusion matrix", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "03_osr_confusion_matrix.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    dist = scored.copy()
    dist["distance / threshold"] = dist.osr_distance_squared_l2 / dist.osr_threshold_squared_l2
    dist["group"] = np.where(dist.class_id.isin([3, 6]), "Known", "Held out")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=dist, x="class_id", y="distance / threshold", hue="group",
                palette={"Known": C["blue"], "Held out": C["rose"]}, showfliers=False, width=.58, ax=ax)
    ax.axhline(1, color=C["plum"], ls="--", lw=1.5, label="OSR rejection boundary")
    ax.set(xlabel="True class", ylabel="Nearest-prototype distance / class threshold")
    ax.set_title("Held-out test embeddings often remain inside known-class radii", loc="left", fontweight="bold")
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(FIG / "04_osr_distance_by_group.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    class_rates = []
    for cid in order:
        predictions = scored.loc[scored.class_id == cid, "osr_prediction"]
        target = "KNOWN" if cid in (3, 6) else "UNKNOWN"
        class_rates.append(float(predictions.eq(target).mean()))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = [C["blue"], C["rose"], C["blue"], C["rose"]]
    bars = ax.bar(["3 · known retained", "5 · held out rejected", "6 · known retained", "8 · held out rejected"],
                  class_rates, color=colors, width=.62)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_ylabel("Rate")
    ax.set_title("OSR performance varies sharply across classes", loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    for bar, value in zip(bars, class_rates):
        ax.text(bar.get_x()+bar.get_width()/2, value+.02, f"{value:.1%}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "05_osr_by_class.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    known_retained = metrics["osr_validation_known_acceptance"]
    simulated_reject = metrics["osr_leave_one_class_out_pseudo_unknown_rejection_rate"]
    heldout_reject = metrics["osr_unknown_recall"]
    knn_reject = metrics["knn_distance_ablation"]["unknown_recall"]
    fig, ax = plt.subplots(figsize=(8.7, 4.9))
    labels = ["Validation known\nretained", "Validation pseudo-unknown\nrejected",
              "Test held-out\nrejected · prototype", "Test held-out\nrejected · k-NN ablation"]
    vals = [known_retained, simulated_reject, heldout_reject, knn_reject]
    bars = ax.bar(labels, vals, color=[C["blue"], C["plum"], C["rose"], C["beige"]], width=.62)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, value+.025, f"{value:.1%}", ha="center", fontweight="bold")
    ax.set_ylim(0, 1.13)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_ylabel("Observed rate")
    ax.set_title("Pseudo-unknown calibration overstates held-out test rejection", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "06_validation_pseudo_vs_test_osr.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("Open-set routing · classes_7 checkpoint · 2,000 test images", fontsize=17, fontweight="bold")
    ax = axes[0, 0]
    bars = ax.bar(["Validation known error", "Test accepted error"], rates, color=[C["blue"], C["rose"]])
    ax.axhline(.05, color=C["plum"], ls="--", label="5% validation target")
    ax.set_ylim(0, max(.22, max(rates)+.08)); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("Validation target is not a test guarantee", loc="left", fontweight="bold"); ax.legend(frameon=False)
    for bar, value in zip(bars, rates): ax.text(bar.get_x()+bar.get_width()/2, value+.012, f"{value:.1%}", ha="center", fontweight="bold")
    ax = axes[0, 1]
    routing = np.array([[int((known & scored.osr_prediction.eq("KNOWN")).sum()), int((known & scored.osr_prediction.eq("UNKNOWN")).sum())],
                        [int((unknown & scored.osr_prediction.eq("KNOWN")).sum()), int((unknown & scored.osr_prediction.eq("UNKNOWN")).sum())]])
    annotations = np.array([[f"{v}\n{v/1000:.1%}" for v in row] for row in routing])
    sns.heatmap(routing/1000*100, annot=annotations, fmt="", cmap=sns.light_palette(C["rose"], as_cmap=True),
                vmin=0, vmax=100, cbar=False, xticklabels=["OSR known", "OSR unknown"],
                yticklabels=["Known classes", "Held-out classes"], ax=ax)
    ax.set_title("OSR result by true group", loc="left", fontweight="bold"); ax.set_xlabel("OSR output")
    ax = axes[1, 0]
    left = np.zeros(4)
    for action, color in action_colors.items():
        values = counts[action].to_numpy(); ax.barh(np.arange(4), values, left=left, color=color, label=action); left += values
    ax.set_yticks(np.arange(4), class_names); ax.invert_yaxis(); ax.set_xlim(0, 540); ax.set_xlabel("Images (n=500 each)")
    ax.set_title("Final action by true class", loc="left", fontweight="bold"); ax.legend(frameon=False, ncol=3)
    ax = axes[1, 1]
    bars = ax.bar(["LOCO pseudo-unknown", "Held-out test"], [simulated_reject, heldout_reject], color=[C["plum"], C["rose"]])
    ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}")); ax.set_title("Simulation-to-test gap", loc="left", fontweight="bold")
    for bar, value in zip(bars, [simulated_reject, heldout_reject]): ax.text(bar.get_x()+bar.get_width()/2, value+.025, f"{value:.1%}", ha="center", fontweight="bold")
    fig.text(.01, -.025, "Class-conditional squared-L2 prototype radii calibrated to retain 95% of known validation cases. Held-out classes are excluded from prototype/retrieval indexes. Test held-out detection remains weak; these results do not support deployment claims.", fontsize=9, color=C["muted"])
    fig.savefig(STAKE / "open-set-deferral-osr.png", dpi=250, bbox_inches="tight")
    fig.savefig(STAKE / "open-set-deferral-osr.pdf", bbox_inches="tight")
    plt.close(fig)

    notes = (f"# Open-set deferral with prototype-distance OSR\n\n"
             f"- Test sample: {len(scored):,} images; 500 each from known classes 3/6 and held-out classes 5/8.\n"
             f"- Primary OSR: class-conditional nearest-prototype squared-L2 radii. Held-out classes are absent from prototype and retrieval indexes. UNKNOWN immediately DEFERs; KNOWN passes to the existing uncertainty policy.\n"
             f"- Validation known acceptance: {known_retained:.2%}; known false-reject {metrics['osr_validation_known_false_reject_rate']:.2%}. Leave-one-class-out pseudo-unknown rejection: {simulated_reject:.2%}.\n"
             f"- Actual held-out test OSR recall: {heldout_reject:.2%}; known false-reject: {metrics['osr_known_false_reject_rate']:.2%}. k-NN ablation unknown recall: {knn_reject:.2%}, known false-reject: {metrics['knn_distance_ablation']['known_false_reject_rate']:.2%}.\n"
             f"- Final actions: `{json.dumps(metrics['actions'], sort_keys=True)}`.\n\n"
             "The simulation-to-test gap is substantial. Validation classes omitted one at a time did not adequately model the true held-out classes. Report this gap explicitly; the results do not demonstrate dependable unknown-class detection. The validation accepted-error cap is a calibration rule, not a test guarantee.\n")
    (STAKE / "chart-notes.md").write_text(notes, encoding="utf-8")
    print(f"Wrote OSR charts to {FIG} and {STAKE}")


if __name__ == "__main__":
    main()
