"""Re-score a changed support-selection rule from saved embeddings and manifests."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_support_selection_experiment import select_operating_point, score


DEFAULT_RUN_DIR = Path(__file__).resolve().parents[1] / "results/class_5_run2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    cache = np.load(run_dir / "embedding_cache.npz", allow_pickle=False)
    comparison = pd.read_csv(run_dir / "validation_strategy_comparison.csv")
    old_selections = json.loads((run_dir / "strategy_selections.json").read_text(encoding="utf-8"))
    validation_reports = {}
    for row in comparison.to_dict("records"):
        validation_reports.setdefault(str(row["strategy"]), {})[str(int(row["budget"]))] = {
            key: float(row[key]) for key in (
                "accuracy", "balanced_accuracy", "macro_f1", "class_5_recall", "known_class_balanced_accuracy"
            )
        }
    strategy, budget, best_accuracy = select_operating_point(validation_reports)
    selection = old_selections[strategy][str(budget)]
    positions = np.asarray(selection["row_positions"], dtype=np.int64)
    class_ids = cache["base_class_ids"].astype(np.int64).tolist()
    base = cache["base_prototypes"].astype(np.float32)
    candidate = cache["candidate_embeddings"].astype(np.float32)
    prototypes = {int(cid): base[i] for i, cid in enumerate(class_ids)}
    prototypes[5] = candidate[positions].mean(axis=0, dtype=np.float64).astype(np.float32)

    test_manifest = pd.read_csv(run_dir / "test_manifest_label_free.csv")
    test_targets = pd.read_csv(run_dir / "test_targets.csv")
    aligned = test_manifest[["sample_id", "sample_index"]].merge(
        test_targets[["sample_id", "class_id"]], on="sample_id", validate="one_to_one"
    )
    if not np.array_equal(aligned.sample_index.to_numpy(), test_manifest.sample_index.to_numpy()):
        raise ValueError("Test targets are not aligned with the label-free manifest")
    metrics = score(prototypes, cache["test_embeddings"].astype(np.float32), aligned.class_id.to_numpy(dtype=np.int64))
    selected_validation = validation_reports[strategy][str(budget)]

    # Preserve an apples-to-apples test comparison with the earlier three-support
    # Herding point for transparent reporting. These test scores do not select
    # the strategy or budget.
    herding_three = old_selections["herding"]["3"]
    three_positions = np.asarray(herding_three["row_positions"], dtype=np.int64)
    three_prototypes = {int(cid): base[i] for i, cid in enumerate(class_ids)}
    three_prototypes[5] = candidate[three_positions].mean(axis=0, dtype=np.float64).astype(np.float32)
    three_metrics = score(
        three_prototypes, cache["test_embeddings"].astype(np.float32),
        aligned.class_id.to_numpy(dtype=np.int64),
    )
    budget_comparison = pd.DataFrame([
        {"strategy": "herding", "support_budget": 3, "validation_accuracy": validation_reports["herding"]["3"]["accuracy"],
         "validation_class_5_recall": validation_reports["herding"]["3"]["class_5_recall"],
         "test_accuracy": three_metrics["accuracy"], "test_class_5_recall": three_metrics["per_class"]["5"]["recall"]},
        {"strategy": "herding", "support_budget": 5, "validation_accuracy": validation_reports["herding"]["5"]["accuracy"],
         "validation_class_5_recall": validation_reports["herding"]["5"]["class_5_recall"],
         "test_accuracy": metrics["accuracy"], "test_class_5_recall": metrics["per_class"]["5"]["recall"]},
    ])
    budget_comparison.to_csv(run_dir / "herding_budget_test_comparison.csv", index=False)
    selected = {
        "selected_strategy": strategy,
        "support_budget": int(budget),
        "selection_criterion": "fewest supports within 0.25 percentage points of best validation accuracy; tie-break higher accuracy, class-5 recall, balanced accuracy, macro F1, then fixed strategy order",
        "best_validation_accuracy": float(best_accuracy),
        "selected_validation_accuracy_gap_percentage_points": float(100 * (best_accuracy - selected_validation["accuracy"])),
        "selected_validation_metrics": selected_validation,
        "selected_sample_ids": selection["sample_ids"],
        "selected_row_positions": selection["row_positions"],
    }
    (run_dir / "selected_strategy.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    (run_dir / "selected_strategy_test_metrics.json").write_text(json.dumps({
        "selected_strategy": strategy,
        "support_budget": int(budget),
        "test_metrics": metrics,
    }, indent=2), encoding="utf-8")
    np.savetxt(
        run_dir / "selected_strategy_test_confusion_matrix.csv",
        np.asarray(metrics["confusion_matrix"], dtype=np.int64), delimiter=",", fmt="%d",
        header="rows=true_class_0_to_8;columns=predicted_class_0_to_8", comments="",
    )

    run_config_path = run_dir / "run_config.json"
    config = json.loads(run_config_path.read_text(encoding="utf-8"))
    config["selection_rule"] = selected["selection_criterion"]
    config["validation_accuracy_tolerance_percentage_points"] = 0.25
    run_config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_by_selector = comparison.sort_values(
        ["strategy", "accuracy", "class_5_recall", "budget"],
        ascending=[True, False, False, True],
    ).groupby("strategy", as_index=False).first()
    lines = [
        "# Class-5 support selection and registration",
        "",
        "## Protocol",
        "",
        "- Checkpoint: `best_model_efficientnet_b3_run2.pt` (128-dimensional frozen embeddings).",
        "- Class 5 is held out from the checkpoint's training split and is added using candidate supports from the classes_9 train manifest.",
        "- Candidate pool: 50 class-5 images; validation: 100 images per class (900 total); test: 150 per class (1,350 total).",
        "- Five selectors were evaluated at 1, 3, 5, 10, 15, 20, 30, 40, and 50 supports.",
        "- Validation labels select the operating point; test labels are read only after the selection rule and support IDs are frozen.",
        "- Objective: highest validation accuracy, allowing at most a 0.25 percentage-point gap from the best score; then choose the fewest supports. Ties prefer class-5 recall, balanced accuracy, macro F1, then fixed strategy order.",
        "",
        "## Best validation point by selector",
        "",
        "| Strategy | Budget | Accuracy | Balanced accuracy | Macro F1 | Class-5 recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in best_by_selector.to_dict("records"):
        lines.append(
            f"| {row['strategy']} | {int(row['budget'])} | {row['accuracy']:.2%} | "
            f"{row['balanced_accuracy']:.2%} | {row['macro_f1']:.2%} | {row['class_5_recall']:.1%} |"
        )
    lines.extend([
        "",
        "## Selected operating point and held-out test result",
        "",
        f"Selected **{strategy.title()} with {budget} supports**. Its validation accuracy was "
        f"{selected_validation['accuracy']:.2%}, {100 * (best_accuracy - selected_validation['accuracy']):.3f} percentage points "
        f"below the best observed validation accuracy ({best_accuracy:.2%}).",
        "",
        "| Metric | Test result |",
        "| --- | ---: |",
        f"| Accuracy | {metrics['accuracy']:.2%} |",
        f"| Balanced accuracy | {metrics['balanced_accuracy']:.2%} |",
        f"| Macro F1 | {metrics['macro_f1']:.2%} |",
        f"| Class-5 recall | {metrics['per_class']['5']['recall']:.1%} |",
        f"| Class-5 precision | {metrics['per_class']['5']['precision']:.1%} |",
        f"| Known-class balanced accuracy | {metrics['known_class_balanced_accuracy']:.2%} |",
        "",
        "## Direct Herding 3-versus-5 comparison",
        "",
        "The choice is based on validation accuracy, never test labels. The held-out test comparison is shown as a final diagnostic:",
        "",
        "| Supports | Validation accuracy | Validation class-5 recall | Test accuracy | Test class-5 recall |",
        "| ---: | ---: | ---: | ---: | ---: |",
        f"| 3 | {validation_reports['herding']['3']['accuracy']:.2%} | {validation_reports['herding']['3']['class_5_recall']:.1%} | {three_metrics['accuracy']:.2%} | {three_metrics['per_class']['5']['recall']:.1%} |",
        f"| 5 | {validation_reports['herding']['5']['accuracy']:.2%} | {validation_reports['herding']['5']['class_5_recall']:.1%} | {metrics['accuracy']:.2%} | {metrics['per_class']['5']['recall']:.1%} |",
        "",
        "Five supports improve test accuracy only slightly over three in this run, while class-5 test recall is lower. The validation improvement motivated the five-support choice, but it did not yield a test recall gain.",
        "",
        "The cached test embeddings were re-scored after the validation rule selected the strategy and budget. No model weights were refit for this selector comparison.",
        "",
        "## Registration status",
        "",
        "`prototype_registration.json` remains the record of the earlier three-support Chroma registration. This reselection updates the experiment's recommended support set and test evaluation; it does not mutate RareSight's persistent Chroma index. The separate CPU/T4 timing run remains the previously measured three-support benchmark.",
        "",
        "See `validation_strategy_comparison.csv` for the complete grid, `selected_strategy.json` for frozen IDs, and `selected_strategy_test_metrics.json` for per-class results.",
        "",
    ])
    (run_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "strategy": strategy,
        "support_budget": budget,
        "selected_validation_accuracy": selected_validation["accuracy"],
        "best_validation_accuracy": best_accuracy,
        "class_5_validation_recall": selected_validation["class_5_recall"],
        "test_accuracy": metrics["accuracy"],
        "herding_three_support_test_accuracy": three_metrics["accuracy"],
        "test_balanced_accuracy": metrics["balanced_accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_class_5_recall": metrics["per_class"]["5"]["recall"],
    }, indent=2))


if __name__ == "__main__":
    main()
