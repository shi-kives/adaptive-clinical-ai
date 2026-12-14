"""Postprocess saved continual-learning predictions and refresh dashboard outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

from rerun_continual_class5 import BASE, DISPLAY, LABELS, METHODS, OUT, ROOT, make_plots, render_report


def scores(y, pred, labels):
    old = np.isin(y, [1, 2, 3, 7, 8])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "old_class_accuracy": float(np.mean(y[old] == pred[old])),
        "class5_precision": float(precision_score(y, pred, labels=[5], average="macro", zero_division=0)),
        "class5_recall": float(recall_score(y, pred, labels=[5], average="macro", zero_division=0)),
    }


def main():
    path = OUT / "continual_metrics_600.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    pred_frame = pd.read_csv(OUT / "test_predictions.csv")
    targets = pd.read_csv(OUT / "test_targets.csv")
    scored = pred_frame.merge(targets, on="sample_id", validate="many_to_one")
    # Keep test labels in a sidecar/scored file, never in the prediction artifact.
    pred_frame.drop(columns=["true_class_id"], errors="ignore").to_csv(OUT / "test_predictions.csv", index=False)
    scored = scored.drop(columns=["true_class_id"], errors="ignore").rename(columns={"class_id": "true_class_id"})
    scored.to_csv(OUT / "scored_test_predictions.csv", index=False)
    y = targets.set_index("sample_id").loc[scored[scored.method == "pre_adaptation"].sample_id, "class_id"].to_numpy()
    baseline_pred = scored[scored.method == "pre_adaptation"].predicted_class_id.to_numpy()
    baseline = scores(y, baseline_pred, metrics["test_classes"])
    baseline_rows = scored[scored.method == "pre_adaptation"]
    baseline_scores = [json.loads(value) for value in baseline_rows.distance_scores_json]
    baseline_old_pred = np.asarray([BASE[int(np.argmax(row[:len(BASE)]))] for row in baseline_scores])
    old_mask = np.isin(y, BASE)
    old_base = float(np.mean(baseline_old_pred[old_mask] == y[old_mask]))
    baseline["six_way_old_class_accuracy"] = baseline["old_class_accuracy"]
    baseline["old_class_accuracy"] = old_base

    rng = np.random.default_rng(42)
    labels = metrics["test_classes"]
    by_class = {c: np.flatnonzero(y == c) for c in labels}
    intervals = {}
    baseline_values = {k: [] for k in ("accuracy", "balanced_accuracy", "macro_f1", "class5_precision", "class5_recall")}
    method_predictions = {}
    method_old_only_predictions = {}
    for method in METHODS:
        subset = scored[scored.method == method]
        method_predictions[method] = subset.set_index("sample_id").loc[
            scored[scored.method == "pre_adaptation"].sample_id, "predicted_class_id"
        ].to_numpy()
        distances = [json.loads(value) for value in subset.set_index("sample_id").loc[
            scored[scored.method == "pre_adaptation"].sample_id, "distance_scores_json"
        ]]
        method_old_only_predictions[method] = np.asarray([BASE[int(np.argmax(row[:len(BASE)]))] for row in distances])
    boot_values = {m: {k: [] for k in ("accuracy", "balanced_accuracy", "macro_f1", "old_class_accuracy", "class5_precision", "class5_recall", "forgetting")} for m in METHODS}
    old_base_values = []
    old_task_boot = {m: [] for m in METHODS}
    for _ in range(1000):
        ix = np.concatenate([rng.choice(by_class[c], size=len(by_class[c]), replace=True) for c in labels])
        before = scores(y[ix], baseline_pred[ix], labels)
        selected_old = np.isin(y[ix], BASE)
        before_old = float(np.mean(baseline_old_pred[ix][selected_old] == y[ix][selected_old]))
        old_base_values.append(before_old)
        for key in baseline_values:
            baseline_values[key].append(before[key])
        for method in METHODS:
            current = scores(y[ix], method_predictions[method][ix], labels)
            for key in current:
                boot_values[method][key].append(current[key])
            boot_values[method]["forgetting"].append(before_old - current["old_class_accuracy"])
            selected_old = np.isin(y[ix], BASE)
            old_task_after = float(np.mean(method_old_only_predictions[method][ix][selected_old] == y[ix][selected_old]))
            old_task_boot[method].append(old_base_values[-1] - old_task_after)

    def ci(values):
        return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]

    metrics["baseline"] = baseline
    metrics["baseline_old_class_accuracy"] = old_base
    metrics["baseline_old_class_accuracy_bootstrap_95ci"] = ci(old_base_values)
    for key, vals in baseline_values.items():
        metrics["baseline"].setdefault("bootstrap_95ci", {})[key] = ci(vals)
    for method in METHODS:
        metrics["methods"][method]["bootstrap_95ci"] = {k: ci(v) for k, v in boot_values[method].items()}
        metrics["methods"][method]["old_class_accuracy_before"] = old_base
        metrics["methods"][method]["forgetting"] = old_base - metrics["methods"][method]["old_class_accuracy"]
        old_mask = np.isin(y, BASE)
        old_task_after = float(np.mean(method_old_only_predictions[method][old_mask] == y[old_mask]))
        metrics["methods"][method]["old_task_accuracy_5way"] = old_task_after
        metrics["methods"][method]["old_task_forgetting_5way"] = old_base - old_task_after
        metrics["methods"][method]["old_task_forgetting_5way_bootstrap_95ci"] = ci(old_task_boot[method])
    metrics["adaptation_configuration"] = {
        "seed": 42, "epochs": 5, "optimizer": "Adam", "learning_rate": 1e-5,
        "trainable_parameters": "projection head plus final EfficientNet-B3 block; BatchNorm layers held in evaluation mode",
        "gradient_clipping_norm": 1.0,
        "class5_support_ids": metrics.get("selected_support_ids", []),
        "replay_buffer": "same fixed 5 herded examples per each of five old classes for replay-only and EWC+replay",
        "ewc_lambda_candidates": [0.1, 1.0, 10.0, 100.0],
        "ewc_lambda_selection": "validation macro F1; balanced accuracy tie-break; never test labels",
        "test_labels": "separate sidecar; joined only after label-free prediction generation",
    }

    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame([{
        "method": DISPLAY[m], "old_accuracy_before": old_base,
        "old_accuracy_after": metrics["methods"][m]["old_class_accuracy"],
        "forgetting": metrics["methods"][m]["forgetting"],
        "old_task_accuracy_5way": metrics["methods"][m]["old_task_accuracy_5way"],
        "old_task_forgetting_5way": metrics["methods"][m]["old_task_forgetting_5way"],
        "class5_precision": metrics["methods"][m]["class5_precision"],
        "class5_recall": metrics["methods"][m]["class5_recall"],
        "accuracy": metrics["methods"][m]["accuracy"],
        "balanced_accuracy": metrics["methods"][m]["balanced_accuracy"],
        "macro_f1": metrics["methods"][m]["macro_f1"],
        "n_test": metrics["test_images"],
        "adaptation_seconds": metrics["methods"][m].get("adaptation_seconds"),
    } for m in METHODS]).to_csv(OUT / "continual_summary.csv", index=False)
    (OUT / "REPORT.md").write_text(render_report(metrics), encoding="utf-8")
    (ROOT / "dashboard/data/raresight_continual_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    summary_path = ROOT / "dashboard/data/raresight_module_evaluation.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.setdefault("continual_smoke_test", summary.get("continual", {}))
        summary["continual"] = metrics
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    state_path = OUT / "fisher_state.pt"
    if state_path.is_file():
        import torch
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if "fisher" in state and "fisher_raw" not in state:
            scale = float(state["metadata"]["normalization_scale"])
            state["fisher_raw"] = {k: v / scale for k, v in state["fisher"].items()}
            state["fisher_normalized"] = state.pop("fisher")
            torch.save(state, state_path)
    make_plots(metrics)
    print(f"Finalized outputs in {OUT}")
    print((OUT / "continual_summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
