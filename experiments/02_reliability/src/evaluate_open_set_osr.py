"""Calibrate class-conditional OSR and score the frozen 2,000-image sample.

The test-facing model receives only the label-free sample manifest. Its targets
are opened only after decisions have been written to disk.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

import deferral
from osr import apply_class_conditional_osr, calibrate_class_conditional_thresholds, distance_matrix_from_signals


EXP_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = EXP_ROOT / "results/open_set_sample_classes_7_seed42_2000"
INFERENCE_MANIFEST = EXP_ROOT / "data/test_inference_classes_3_6_known_5_8_unknown_2000_seed42.csv"
TARGETS_SIDECAR = EXP_ROOT / "data/test_targets_classes_3_6_known_5_8_unknown_2000_seed42.csv"
DEFAULT_CHECKPOINT = EXP_ROOT.parent / "01_annotation/results/models/classes_7_eb3.pt"
DEFAULT_RARE_SIGHT = EXP_ROOT.parents[2] / "rare-sight"
KNOWN_CLASSES = [3, 6]
HELD_OUT_CLASSES = [5, 8]


def _known_metrics(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"n": 0, "accuracy": None, "balanced_accuracy": None, "macro_f1": None,
                "per_class_recall": {str(c): None for c in KNOWN_CLASSES}}
    y = frame["class_id"].to_numpy(dtype=np.int64)
    p = frame["model_prediction"].to_numpy(dtype=np.int64)
    remapped = np.asarray([value if value in KNOWN_CLASSES else -1 for value in p], dtype=np.int64)
    matrix = confusion_matrix(y, remapped, labels=[3, 6, -1])
    recalls = {}
    f1s = []
    for row, cid in enumerate(KNOWN_CLASSES):
        support = int(matrix[row].sum())
        tp = int(matrix[row, row])
        predicted = int(matrix[:, row].sum())
        recall = tp / support if support else None
        precision = tp / predicted if predicted else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if recall is not None and precision + recall else 0.0
        recalls[str(cid)] = recall
        if recall is not None:
            f1s.append(f1)
    n = len(y)
    return {
        "n": int(n),
        "accuracy": float((matrix[0, 0] + matrix[1, 1]) / n),
        "balanced_accuracy": float(np.mean([v for v in recalls.values() if v is not None])),
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "per_class_recall": recalls,
        "confusion_labels": [3, 6, "other_model_class"],
        "confusion_matrix": matrix.tolist(),
    }


def _ratio(numerator: int, denominator: int):
    return float(numerator / denominator) if denominator else None


def _knn_mean5_distance(frame: pd.DataFrame) -> np.ndarray:
    values = []
    for item in frame["retrieved_supports"]:
        neighbors = json.loads(item) if isinstance(item, str) else item
        if not neighbors:
            raise ValueError("k-NN distance requires retrieved support neighbors")
        values.append(float(np.mean([float(row["distance"]) for row in neighbors[:5]])))
    return np.asarray(values, dtype=np.float64)


def evaluate_saved_open_set_run(
    *, checkpoint_path: Path, raresight_root: Path, batch_size: int = 8,
    max_known_false_reject_rate: float = 0.05, num_threads: int = 4,
) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if not INFERENCE_MANIFEST.is_file() or not TARGETS_SIDECAR.is_file():
        raise FileNotFoundError("The reproducible 2,000-row inference manifest and separate target sidecar are required")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    torch.set_num_threads(num_threads)
    datasets = deferral._load_raresight_modules(raresight_root)[0]
    datasets.CACHE_ROOT = EXP_ROOT / "data/pathmnist_cache"

    runtime = deferral.prepare_inference_runtime(
        config_name="classes_7", checkpoint_path=checkpoint_path,
        raresight_root=raresight_root, batch_size=batch_size,
    )
    class_ids = [int(value) for value in runtime["class_ids"]]
    if set(HELD_OUT_CLASSES) & set(class_ids):
        raise ValueError(f"Held-out classes must be absent from prototype index: {HELD_OUT_CLASSES}")
    if not set(KNOWN_CLASSES).issubset(class_ids):
        raise ValueError("The expected known classes 3 and 6 are missing from the index")
    if set(runtime["prototype_collection"].get(include=["metadatas"])["metadatas"][i]["class_id"]
           for i in range(runtime["prototype_collection"].count())) != set(class_ids):
        raise ValueError("Prototype index does not exactly match the classes_7 training manifest")
    support_metadata = runtime["support_collection"].get(include=["metadatas"])["metadatas"]
    if set(int(item["class_id"]) for item in support_metadata) != set(class_ids):
        raise ValueError("Retrieval index contains missing or held-out classes")

    validation_raw, validation_manifest = deferral.infer_with_runtime(runtime, split="val")
    validation_labels = deferral._labels_for_signals(validation_manifest, validation_raw)
    validation_knn_scores = _knn_mean5_distance(validation_raw)
    knn_threshold = float(np.quantile(validation_knn_scores, 0.95, method="higher"))
    osr_policy = calibrate_class_conditional_thresholds(
        distance_matrix_from_signals(validation_raw, class_ids),
        validation_labels,
        class_ids,
        max_known_false_reject_rate=max_known_false_reject_rate,
    )
    old_ood_cutoff = float(np.percentile(
        validation_raw["nearest_prototype_distance"].to_numpy(dtype=np.float64), 95.0
    ))
    validation_signals = deferral._annotate_uncertainty(
        validation_raw, old_ood_cutoff,
        runtime["confidence"].distance_flag, runtime["confidence"].overall_uncertainty,
    )
    base_policy = deferral.calibrate_policy(validation_signals, validation_labels, error_cap=0.05)
    policy = {
        **base_policy,
        "config": "classes_7",
        "checkpoint": str(checkpoint_path),
        "known_class_ids": class_ids,
        "held_out_test_class_ids": HELD_OUT_CLASSES,
        "held_out_classes_in_prototype_index": sorted(set(HELD_OUT_CLASSES) & set(class_ids)),
        "held_out_classes_in_retrieval_index": sorted(set(HELD_OUT_CLASSES) & set(int(x["class_id"]) for x in support_metadata)),
        "ood_distance_threshold": old_ood_cutoff,
        "ood_threshold_percentile": 95.0,
        "distance_metric": "squared Euclidean distance (Chroma hnsw:space=l2)",
        "osr": osr_policy,
        "osr_action_rule": "OSR UNKNOWN -> immediate DEFER; OSR KNOWN -> existing uncertainty policy unchanged",
        "knn_distance_ablation": {
            "method": "mean squared-L2 distance of the five nearest training-support retrievals",
            "threshold_squared_l2": knn_threshold,
            "threshold_rule": "95th percentile of known validation scores",
            "validation_known_acceptance": float(np.mean(validation_knn_scores <= knn_threshold)),
            "uses_same_training_only_support_index": True,
            "is_primary_osr": False,
        },
    }

    # Save the frozen policy before test targets are opened.
    (RUN_DIR / "calibrated_policy.json").write_text(json.dumps(policy, indent=2, allow_nan=False), encoding="utf-8")
    validation_osr = deferral._annotate_uncertainty(
        apply_class_conditional_osr(validation_raw, osr_policy), old_ood_cutoff,
        runtime["confidence"].distance_flag, runtime["confidence"].overall_uncertainty,
    )
    validation_osr.to_csv(RUN_DIR / "validation_osr_signals.csv", index=False)

    # The prior model-facing outputs were produced from the same frozen sample,
    # after its labels had been excluded. UNKNOWN bypasses uncertainty; KNOWN
    # keeps the prior decision and signals verbatim.
    inference_manifest = pd.read_csv(INFERENCE_MANIFEST)
    if set(inference_manifest.columns) != {"sample_id", "sample_index", "split"}:
        raise ValueError("Inference manifest must be label-free")
    old_path = RUN_DIR / "test_decisions_label_free.csv"
    old = pd.read_csv(old_path)
    if len(old) != len(inference_manifest) or "class_id" in old.columns:
        raise ValueError("Existing label-free inference output does not match the sample manifest")
    merged_ids = old[["sample_id", "sample_index"]].merge(
        inference_manifest[["sample_id", "sample_index"]],
        on=["sample_id", "sample_index"], how="outer", indicator=True,
    )
    if not merged_ids["_merge"].eq("both").all():
        raise ValueError("Existing predictions do not match the fixed open-set sample")

    osr_test = apply_class_conditional_osr(old, osr_policy)
    test_knn_scores = _knn_mean5_distance(osr_test)
    osr_test["knn_mean5_distance_squared_l2"] = test_knn_scores
    osr_test["knn_distance_threshold_squared_l2"] = knn_threshold
    osr_test["knn_distance_osr_prediction"] = np.where(test_knn_scores <= knn_threshold, "KNOWN", "UNKNOWN")
    unknown = osr_test["osr_prediction"].eq("UNKNOWN")
    osr_test.loc[unknown, "decision"] = "DEFER"
    osr_test.loc[unknown, "display_prediction"] = np.nan
    osr_test.loc[unknown, "ood_flag"] = True
    osr_test.loc[unknown, "uncertainty_level"] = "NOT_ASSESSED_OSR_UNKNOWN"
    osr_test.loc[unknown, "uncertainty_score"] = np.nan
    osr_test.loc[unknown, "uncertainty_reasons"] = osr_test.loc[unknown, "osr_reason"].map(
        lambda reason: json.dumps([reason], allow_nan=False)
    )
    decisions_path = RUN_DIR / "test_decisions_label_free.csv"
    osr_test.to_csv(decisions_path, index=False)

    # Only now join the separate test-target sidecar to calculate evaluation.
    targets = pd.read_csv(TARGETS_SIDECAR)
    if set(targets.columns) != {"sample_id", "sample_index", "class_id", "class_group"}:
        raise ValueError("Unexpected test target sidecar schema")
    scored = osr_test.merge(targets, on=["sample_id", "sample_index"], validate="one_to_one")
    if len(scored) != 2000 or scored.groupby("class_id").size().to_dict() != {3: 500, 5: 500, 6: 500, 8: 500}:
        raise ValueError("Open-set test targets must contain 500 samples from each of classes 3, 5, 6, and 8")
    known_mask = scored["class_id"].isin(KNOWN_CLASSES).to_numpy()
    unknown_mask = scored["class_id"].isin(HELD_OUT_CLASSES).to_numpy()
    predicted_unknown = scored["osr_prediction"].eq("UNKNOWN").to_numpy()
    deferred = scored["decision"].eq("DEFER").to_numpy()
    accepted = scored["decision"].eq("ACCEPT").to_numpy()
    osr_cm = confusion_matrix(unknown_mask, predicted_unknown, labels=[False, True])
    knn_unknown = scored["knn_distance_osr_prediction"].eq("UNKNOWN").to_numpy()
    knn_cm = confusion_matrix(unknown_mask, knn_unknown, labels=[False, True])
    defer_cm = confusion_matrix(unknown_mask, deferred, labels=[False, True])
    route_cm = confusion_matrix(unknown_mask, ~accepted, labels=[False, True])
    metrics = {
        "checkpoint_config": "classes_7",
        "sample_size": int(len(scored)),
        "samples_by_true_class": {str(int(cid)): int(count) for cid, count in scored.groupby("class_id").size().items()},
        "known_class_ids": KNOWN_CLASSES,
        "held_out_class_ids": HELD_OUT_CLASSES,
        "known_samples_model_metrics": _known_metrics(scored.loc[known_mask]),
        "accepted_known_samples_metrics": _known_metrics(scored.loc[known_mask & accepted]),
        "known_auto_accept_coverage": _ratio(int((known_mask & accepted).sum()), int(known_mask.sum())),
        "unknown_not_auto_accepted_rate": _ratio(int((unknown_mask & ~accepted).sum()), int(unknown_mask.sum())),
        "unknown_DEFER_recall": _ratio(int((unknown_mask & deferred).sum()), int(unknown_mask.sum())),
        "known_DEFER_false_positive_rate": _ratio(int((known_mask & deferred).sum()), int(known_mask.sum())),
        "DEFER_OOD_precision": _ratio(int((unknown_mask & deferred).sum()), int(deferred.sum())),
        "osr_unknown_recall": _ratio(int((unknown_mask & predicted_unknown).sum()), int(unknown_mask.sum())),
        "osr_known_false_reject_rate": _ratio(int((known_mask & predicted_unknown).sum()), int(known_mask.sum())),
        "osr_unknown_precision": _ratio(int((unknown_mask & predicted_unknown).sum()), int(predicted_unknown.sum())),
        "osr_confusion_labels": ["known", "unknown"],
        "osr_confusion_rows_truth_columns_prediction": osr_cm.tolist(),
        "knn_distance_ablation": {
            **policy["knn_distance_ablation"],
            "known_false_reject_rate": _ratio(int((known_mask & knn_unknown).sum()), int(known_mask.sum())),
            "unknown_recall": _ratio(int((unknown_mask & knn_unknown).sum()), int(unknown_mask.sum())),
            "unknown_precision": _ratio(int((unknown_mask & knn_unknown).sum()), int(knn_unknown.sum())),
            "confusion_labels": ["known", "unknown"],
            "confusion_rows_truth_columns_prediction": knn_cm.tolist(),
        },
        "strict_ood_confusion_rows_truth_columns_not_DEFER_then_DEFER": defer_cm.tolist(),
        "clinician_routing_confusion_rows_truth_columns_ACCEPT_then_REVIEW_or_DEFER": route_cm.tolist(),
        "validation_accepted_error_cap": 0.05,
        "validation_accepted_error_observed": base_policy["validation_accepted_error"],
        "osr_validation_known_acceptance": osr_policy["validation_known_acceptance"],
        "osr_validation_known_false_reject_rate": osr_policy["validation_known_false_reject_rate"],
        "osr_leave_one_class_out_pseudo_unknown_rejection_rate": osr_policy["leave_one_class_out_pseudo_unknown_rejection_rate"],
        "osr_policy": osr_policy,
        "actions": {str(action): int(count) for action, count in scored["decision"].value_counts().items()},
    }
    four_class_order = [3, 5, 6, 8]
    model_class_ids = sorted(class_ids)
    four_cm = np.zeros((len(four_class_order), len(model_class_ids)), dtype=np.int64)
    for row_index, true_class in enumerate(four_class_order):
        predictions = scored.loc[scored["class_id"] == true_class, "model_prediction"].to_numpy(dtype=np.int64)
        for column_index, predicted_class in enumerate(model_class_ids):
            four_cm[row_index, column_index] = int(np.sum(predictions == predicted_class))
    recalls = {
        str(true_class): (
            float(four_cm[row_index, model_class_ids.index(true_class)] / four_cm[row_index].sum())
            if true_class in model_class_ids and four_cm[row_index].sum() else 0.0
        )
        for row_index, true_class in enumerate(four_class_order)
    }
    truth = scored["class_id"].to_numpy(dtype=np.int64)
    predictions = scored["model_prediction"].to_numpy(dtype=np.int64)
    metrics["four_strata_sample_metrics"] = {
        "sample_size": int(len(scored)),
        "samples_per_true_class": {str(cid): int(np.sum(truth == cid)) for cid in four_class_order},
        "accuracy": float(np.mean(truth == predictions)),
        "balanced_accuracy": float(np.mean(list(recalls.values()))),
        "macro_f1": float(f1_score(truth, predictions, labels=four_class_order, average="macro", zero_division=0)),
        "per_class_recall": recalls,
        "confusion_true_rows_predicted_columns": four_cm.tolist(),
        "true_class_labels": four_class_order,
        "predicted_class_labels": model_class_ids,
        "note": "The classes_7 model predicts its seven trained classes; held-out-class detection is evaluated by OSR routing separately.",
    }
    (RUN_DIR / "sample_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--raresight-root", type=Path, default=DEFAULT_RARE_SIGHT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--known-false-reject-cap", type=float, default=0.05)
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()
    result = evaluate_saved_open_set_run(
        checkpoint_path=args.checkpoint.resolve(), raresight_root=args.raresight_root.resolve(),
        batch_size=args.batch_size, max_known_false_reject_rate=args.known_false_reject_cap,
        num_threads=args.num_threads,
    )
    print(json.dumps({key: result[key] for key in (
        "known_auto_accept_coverage", "unknown_not_auto_accepted_rate", "unknown_DEFER_recall",
        "osr_unknown_recall", "osr_known_false_reject_rate", "osr_leave_one_class_out_pseudo_unknown_rejection_rate",
        "knn_distance_ablation", "actions",
    )}, indent=2))


if __name__ == "__main__":
    main()
