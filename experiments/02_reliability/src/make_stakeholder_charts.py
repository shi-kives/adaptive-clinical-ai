"""Create presentation-ready charts from the completed open-set pilot outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = EXPERIMENT_ROOT / "results" / "open_set_sample_classes_7_seed42"
DATA_DIR = EXPERIMENT_ROOT / "data"
OUTPUT_DIR = EXPERIMENT_ROOT / "results" / "stakeholder_charts"

COLORS = {
    "accept": "#356A8A",
    "review": "#E3AD45",
    "defer": "#C6534C",
    "ink": "#253342",
    "muted": "#687887",
    "grid": "#D8DEE5",
    "known": "#358C77",
    "heldout": "#C6534C",
}


def wilson_interval(successes: int, total: int, z: float = 1.96):
    """Wilson score interval for a binomial rate; returns proportions."""
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / total + z2 / (4 * total**2)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _rate_errors(successes, total):
    low, high = wilson_interval(int(successes), int(total))
    rate = successes / total if total else 0.0
    return rate, rate - low, high - rate


def build_dashboard():
    if not (RUN_DIR / "test_decisions_label_free.csv").is_file():
        raise FileNotFoundError(f"Missing inference outputs in {RUN_DIR}")
    decisions = pd.read_csv(RUN_DIR / "test_decisions_label_free.csv")
    targets = pd.read_csv(DATA_DIR / "test_targets_classes_3_6_known_5_8_unknown_seed42.csv")
    policy = json.loads((RUN_DIR / "calibrated_policy.json").read_text(encoding="utf-8"))
    scored = decisions.merge(targets, on=["sample_id", "sample_index"], validate="one_to_one")

    known_ids = [3, 6]
    heldout_ids = [5, 8]
    accepted = scored["decision"].eq("ACCEPT")
    known = scored["class_id"].isin(known_ids)
    heldout = scored["class_id"].isin(heldout_ids)
    known_count = int(known.sum())
    heldout_count = int(heldout.sum())
    accepted_count = int(accepted.sum())
    accepted_correct = int((accepted & scored["model_prediction"].eq(scored["class_id"])).sum())
    accepted_errors = accepted_count - accepted_correct
    unknown_routed = int((heldout & ~accepted).sum())
    known_correct = int((known & scored["model_prediction"].eq(scored["class_id"])).sum())

    val_n = int(policy["validation_count"])
    val_accepted = int(policy["validation_accept_count"])
    val_errors = int(round(float(policy["validation_accepted_error"]) * val_accepted))
    val_low, val_high = wilson_interval(val_errors, val_accepted)
    test_risk, test_err_low, test_err_high = _rate_errors(accepted_errors, accepted_count)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelcolor": COLORS["ink"],
        "text.color": COLORS["ink"],
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["ink"],
        "axes.edgecolor": COLORS["grid"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle(
        "Deferral pilot: strong known-class results, weak held-out detection",
        fontsize=17,
        fontweight="bold",
        color=COLORS["ink"],
    )

    # Panel 1: the selected validation point versus the observed open-set test risk.
    ax = axes[0, 0]
    labels = [
        f"Known-only validation\n{val_errors}/{val_accepted} accepted errors",
        f"Mixed open-set test\n{accepted_errors}/{accepted_count} accepted errors",
    ]
    rates = np.array([val_errors / val_accepted, test_risk]) * 100
    low_ci = np.array([val_errors / val_accepted - val_low, test_err_low]) * 100
    high_ci = np.array([val_high - val_errors / val_accepted, test_err_high]) * 100
    y = np.arange(2)
    ax.barh(y, rates, color=[COLORS["accept"], COLORS["heldout"]], height=0.52)
    ax.errorbar(rates, y, xerr=np.vstack([low_ci, high_ci]), fmt="none", ecolor=COLORS["ink"], capsize=4, lw=1.2)
    ax.axvline(5, color=COLORS["ink"], linestyle="--", lw=1.4, label="5% validation target")
    for yy, value in zip(y, rates):
        ax.text(value + 1.2, yy, f"{value:.2f}%", va="center", fontweight="bold")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(65, float(rates.max() + 12)))
    ax.set_xlabel("Error among automatically ACCEPTed cases (%)")
    ax.set_title("The validation result did not transfer to the open-set mix", loc="left", pad=10)
    ax.legend(frameon=False, loc="lower right")
    ax.text(
        0.02, -0.28,
        f"Validation coverage: {val_accepted}/{val_n} ({val_accepted / val_n:.1%}); "
        f"test ACCEPT coverage: {accepted_count}/{len(scored)} ({accepted_count / len(scored):.1%}).",
        transform=ax.transAxes, fontsize=9, color=COLORS["muted"], va="top",
    )

    # Panel 2: outcomes that matter to the operating decision.
    ax = axes[0, 1]
    outcomes = [
        ("Known-class prediction correct", known_correct, known_count, COLORS["known"]),
        ("Held-out images ACCEPTed", int((heldout & accepted).sum()), heldout_count, COLORS["heldout"]),
        ("Held-out images routed", unknown_routed, heldout_count, COLORS["review"]),
    ]
    vals = []
    err_l = []
    err_h = []
    for _, successes, total, _ in outcomes:
        rate, lo, hi = _rate_errors(successes, total)
        vals.append(rate * 100)
        err_l.append(lo * 100)
        err_h.append(hi * 100)
    yy = np.arange(len(outcomes))
    ax.barh(yy, vals, color=[row[3] for row in outcomes], height=0.55)
    ax.errorbar(vals, yy, xerr=np.vstack([err_l, err_h]), fmt="none", ecolor=COLORS["ink"], capsize=4, lw=1.2)
    for ypos, (label, successes, total, _), value in zip(yy, outcomes, vals):
        ax.text(value + 2, ypos, f"{successes}/{total}  ({value:.0f}%)", va="center", fontweight="bold")
    ax.set_yticks(yy, [row[0] for row in outcomes])
    ax.invert_yaxis()
    ax.set_xlim(0, 125)
    ax.set_xlabel("Observed proportion (%) · whiskers: 95% Wilson interval")
    ax.set_title("Held-out classes were almost always auto-accepted", loc="left", pad=10)

    # Panel 3: per-class workload; color is paired with explicit action labels.
    ax = axes[1, 0]
    class_order = [3, 6, 5, 8]
    class_labels = ["3 · known", "6 · known", "5 · held out", "8 · held out"]
    action_colors = {"ACCEPT": COLORS["accept"], "REVIEW": COLORS["review"], "DEFER": COLORS["defer"]}
    left = np.zeros(len(class_order), dtype=float)
    for action_name in ("ACCEPT", "REVIEW", "DEFER"):
        counts = np.array([
            int(((scored["class_id"] == cid) & (scored["decision"] == action_name)).sum())
            for cid in class_order
        ])
        ax.barh(np.arange(len(class_order)), counts, left=left, color=action_colors[action_name], height=0.6, label=action_name)
        for i, (count, start) in enumerate(zip(counts, left)):
            if count:
                ax.text(start + count / 2, i, str(int(count)), ha="center", va="center", color="white", fontweight="bold")
        left += counts
    ax.set_yticks(np.arange(len(class_order)), class_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 28)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Number of sampled images (n=25 per class)")
    ax.set_title("Decision counts by true class", loc="left", pad=10)
    ax.legend(frameon=False, ncol=3, loc="lower right")

    # Panel 4: open-set routing table as a row-normalized matrix.
    ax = axes[1, 1]
    matrix = np.array([
        [int((known & accepted).sum()), int((known & ~accepted).sum())],
        [int((heldout & accepted).sum()), int((heldout & ~accepted).sum())],
    ])
    row_totals = matrix.sum(axis=1, keepdims=True)
    row_rates = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float), where=row_totals != 0) * 100
    ax.imshow(row_rates, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks([0, 1], ["Auto-accepted", "Clinician-routed"])
    ax.set_yticks([0, 1], ["Known (3/6)", "Held out (5/8)"])
    ax.set_title("Known-versus-held-out routing", loc="left", pad=10)
    ax.set_xlabel("Decision outcome")
    for i in range(2):
        for j in range(2):
            color = "white" if row_rates[i, j] > 55 else COLORS["ink"]
            ax.text(j, i, f"{matrix[i,j]}\n{row_rates[i,j]:.0f}% of row", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.text(
        0.01, -0.015,
        "Pilot only: n=25 per class. The ACCEPT cutoff was selected on the same known-only validation set shown above; "
        "the 5% cap is not an independent guarantee. Classes 5/8 were absent from model training and validation calibration. "
        "Do not use this pilot to claim safe open-set performance.",
        ha="left", va="bottom", fontsize=9, color=COLORS["muted"], wrap=True,
    )
    fig.savefig(OUTPUT_DIR / "open-set-deferral-pilot.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "open-set-deferral-pilot.pdf", bbox_inches="tight")
    plt.close(fig)

    notes = f"""# Open-set deferral pilot: chart notes

The classes_7 model automatically accepted {accepted_count}/100 sampled cases.
Among the {known_count} known-class cases (classes 3 and 6), it predicted
{known_correct} correctly ({known_correct / known_count:.1%}). Among {heldout_count}
held-out cases (classes 5 and 8), it auto-accepted {int((heldout & accepted).sum())}
and routed {unknown_routed} to a clinician. Mixed-set ACCEPT error was
{accepted_errors}/{accepted_count} ({test_risk:.1%}).

The policy was selected on the same 700-image, known-only validation set where
it accepted {val_accepted} cases and made {val_errors} errors
({val_errors / val_accepted:.2%} accepted error). It reached that result by
selecting the cutoff on validation; this is not an independent test estimate.
The sampled test mix includes held-out classes, so its risk is not directly
comparable to known-only validation risk. Wilson intervals are displayed for
sampled proportions, but do not account for validation threshold selection.

The test sample is a pilot with 25 images per class. A later open-set policy
should be calibrated using separate validation examples from held-out classes
and then evaluated on untouched test images.
"""
    (OUTPUT_DIR / "chart-notes.md").write_text(notes, encoding="utf-8")
    return OUTPUT_DIR


if __name__ == "__main__":
    print(build_dashboard())
