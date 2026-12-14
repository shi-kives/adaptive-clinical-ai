"""Evaluate saved RareSight EWC/replay checkpoints on a larger fixed test set.

The model receives images from a label-free 600-row manifest. Targets are
joined only after label-free predictions have been saved. The source test set
is the class-balanced Experiment 3 test manifest (150 rows for each of
classes 0, 3, 5, and 7).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score


ROOT = Path(__file__).resolve().parents[2]
RARE_ROOT = Path(r"C:\Users\shriya\rare-sight")
EXP3_RUN = ROOT / "experiments/03_rapid_onboarding/001_set_selection/results/class_5_run2"
RARE_OUTPUT = RARE_ROOT / "results/module_evaluation"
DATA_CACHE = RARE_ROOT / "data/cache/pathmnist_224_12629854322_1785174475605311200"
OUT = ROOT / "dashboard/data"
CLASS_IDS = [0, 3, 5, 7]
OLD_CLASS_IDS = [0, 3, 7]
SAMPLE_PER_CLASS = 150
BATCH_SIZE = 16
BOOTSTRAP_REPLICATES = 1000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 1.0]
    p = successes / total
    denom = 1 + z*z/total
    center = (p + z*z/(2*total)) / denom
    half = z * np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denom
    return [float(max(0, center-half)), float(min(1, center+half))]


def stratified_bootstrap(y: np.ndarray, pred: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    by_class = {cid: np.flatnonzero(y == cid) for cid in CLASS_IDS}
    draws = {"accuracy": [], "balanced_accuracy": [], "macro_f1": []}
    for _ in range(BOOTSTRAP_REPLICATES):
        indices = np.concatenate([rng.choice(by_class[cid], len(by_class[cid]), replace=True) for cid in CLASS_IDS])
        yt, yp = y[indices], pred[indices]
        draws["accuracy"].append(float(accuracy_score(yt, yp)))
        draws["balanced_accuracy"].append(float(balanced_accuracy_score(yt, yp)))
        draws["macro_f1"].append(float(f1_score(yt, yp, labels=CLASS_IDS, average="macro", zero_division=0)))
    return {key: [float(np.quantile(values, .025)), float(np.quantile(values, .975))]
            for key, values in draws.items()}


def load_model(checkpoint_path: Path, device: torch.device):
    from src.models.embedding_generator import EmbeddingGenerator

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise ValueError(f"No model_state_dict in {checkpoint_path}")
    model = EmbeddingGenerator("efficientnet_b3", 128, pretrained=False)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def embed_indices(model, indices: list[int], images_mm, transform, device) -> np.ndarray:
    vectors = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), BATCH_SIZE):
            batch_indices = indices[start:start+BATCH_SIZE]
            tensors = [transform(image=np.asarray(images_mm[index]))["image"] for index in batch_indices]
            output = model(torch.stack(tensors).to(device))
            vectors.append(output.float().cpu().numpy())
    return np.concatenate(vectors, axis=0).astype(np.float32, copy=False)


def embed_support_tensor(model, images: torch.Tensor, device: torch.device) -> np.ndarray:
    vectors = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), BATCH_SIZE):
            output = model(images[start:start+BATCH_SIZE].to(device))
            vectors.append(output.float().cpu().numpy())
    return np.concatenate(vectors, axis=0).astype(np.float32, copy=False)


def make_prototypes(model, replay_buffer, device: torch.device) -> dict[int, np.ndarray]:
    prototypes = {}
    for name in replay_buffer.get_all_classes():
        class_id = int(replay_buffer.buffer[name]["label"])
        embeddings = embed_support_tensor(model, replay_buffer.buffer[name]["images"], device)
        prototypes[class_id] = embeddings.mean(axis=0, dtype=np.float64).astype(np.float32)
    return prototypes


def classify(embeddings: np.ndarray, prototypes: dict[int, np.ndarray], class_order: list[int]) -> np.ndarray:
    centers = np.stack([prototypes[cid] for cid in class_order])
    squared_distances = ((embeddings[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.asarray(class_order, dtype=np.int64)[squared_distances.argmin(axis=1)]


def report_metrics(y: np.ndarray, pred: np.ndarray, seed: int) -> dict:
    recalls = recall_score(y, pred, labels=CLASS_IDS, average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=CLASS_IDS)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "accuracy_wilson_95_ci": wilson_interval(int(np.sum(y == pred)), len(y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=CLASS_IDS, average="macro", zero_division=0)),
        "stratified_bootstrap_95_ci": stratified_bootstrap(y, pred, seed),
        "per_class_recall": {
            str(cid): {"recall": float(value), "wilson_95_ci": wilson_interval(int(cm[i, i]), int(cm[i].sum()))}
            for i, (cid, value) in enumerate(zip(CLASS_IDS, recalls))
        },
        "confusion_matrix_labels": CLASS_IDS,
        "confusion_matrix_true_rows_predicted_columns": cm.tolist(),
    }


def main() -> None:
    if not RARE_ROOT.is_dir():
        raise FileNotFoundError(f"RareSight checkout not found: {RARE_ROOT}")
    if not EXP3_RUN.is_dir():
        raise FileNotFoundError(f"Expected source test run: {EXP3_RUN}")
    sys.path.insert(0, str(RARE_ROOT))
    from src.continual.replay_buffer import ReplayBuffer
    from src.data.preprocessing import get_transform

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    source_manifest = pd.read_csv(EXP3_RUN / "test_manifest_label_free.csv")
    source_targets = pd.read_csv(EXP3_RUN / "test_targets.csv")
    if "class_id" in source_manifest.columns:
        raise ValueError("Source model-facing manifest must be label-free")
    eligible = source_manifest.merge(source_targets[["sample_id", "class_id"]], on="sample_id", validate="one_to_one")
    eligible = eligible[eligible.class_id.isin(CLASS_IDS)]
    if set(eligible.groupby("class_id").size().to_dict().keys()) != set(CLASS_IDS):
        raise ValueError("The fixed test partition is missing one or more evaluation classes")
    chosen = pd.concat([
        eligible[eligible.class_id == cid].sample(n=SAMPLE_PER_CLASS, random_state=8400 + cid)
        for cid in CLASS_IDS
    ], ignore_index=True).sort_values("sample_index").reset_index(drop=True)
    if chosen.sample_index.duplicated().any() or len(chosen) != SAMPLE_PER_CLASS * len(CLASS_IDS):
        raise ValueError("Balanced test subset contains duplicate indices or unexpected size")
    inference_manifest = chosen[["sample_id", "sample_index", "split"]].copy()
    target_sidecar = chosen[["sample_id", "sample_index", "class_id"]].copy()
    manifest_path = OUT / "raresight_ewc_test_manifest_600_label_free.csv"
    targets_path = OUT / "raresight_ewc_test_targets_600.csv"
    predictions_path = OUT / "raresight_ewc_test_predictions_600_label_free.csv"
    inference_manifest.to_csv(manifest_path, index=False)
    target_sidecar.to_csv(targets_path, index=False)

    cache_path = DATA_CACHE / "test_images.npy"
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    images_mm = np.load(cache_path, mmap_mode="r")
    indices = inference_manifest.sample_index.astype(int).tolist()
    if max(indices) >= len(images_mm):
        raise ValueError("Manifest sample index exceeds cached PathMNIST test array length")
    transform = get_transform("path", "test")

    started = time.perf_counter()
    query_embeddings = {}
    checkpoint_specs = {
        "baseline_classes_3": RARE_ROOT / "results/models/classes_3_eb3.pt",
        "ewc_replay": RARE_OUTPUT / "classes_3_after_class5_ewc.pt",
        "replay_only_control": RARE_OUTPUT / "classes_3_after_class5_replay_only.pt",
    }
    for name, path in checkpoint_specs.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        model = load_model(path, device)
        query_embeddings[name] = embed_indices(model, indices, images_mm, transform, device)
        del model

    # Label-free predictions are saved before opening the selected target sidecar.
    buffers = {
        "ewc_replay": ReplayBuffer.load(RARE_OUTPUT / "replay_buffer.pt"),
        "replay_only_control": ReplayBuffer.load(RARE_OUTPUT / "replay_buffer_no_ewc.pt"),
    }
    prediction_columns = {"sample_id": inference_manifest.sample_id.to_numpy(),
                          "sample_index": inference_manifest.sample_index.to_numpy()}
    for name, path in checkpoint_specs.items():
        model = load_model(path, device)
        if name == "baseline_classes_3":
            prototypes = make_prototypes(model, buffers["replay_only_control"], device)
            prototypes = {cid: vector for cid, vector in prototypes.items() if cid in OLD_CLASS_IDS}
            order = OLD_CLASS_IDS
        else:
            prototypes = make_prototypes(model, buffers[name], device)
            order = CLASS_IDS
            if set(prototypes) != set(CLASS_IDS):
                raise ValueError(f"{name} replay buffer must contain only classes {CLASS_IDS}; found {sorted(prototypes)}")
        prediction_columns[f"{name}_prediction"] = classify(query_embeddings[name], prototypes, order)
        del model
    predictions = pd.DataFrame(prediction_columns)
    predictions.to_csv(predictions_path, index=False)

    # Evaluation begins only after the label-free output is on disk.
    targets = pd.read_csv(targets_path)
    scored = predictions.merge(targets, on=["sample_id", "sample_index"], validate="one_to_one")
    if len(scored) != SAMPLE_PER_CLASS * len(CLASS_IDS) or scored.groupby("class_id").size().to_dict() != {c: SAMPLE_PER_CLASS for c in CLASS_IDS}:
        raise ValueError("Saved targets do not align with the balanced test manifest")
    y = scored.class_id.to_numpy(dtype=np.int64)

    metrics = {
        "evaluation": {
            "protocol": "fixed held-out test partition; 150 samples per class; no test labels enter model input or prototype construction",
            "sample_size": int(len(scored)),
            "samples_per_class": {str(cid): int((y == cid).sum()) for cid in CLASS_IDS},
            "old_classes": OLD_CLASS_IDS,
            "added_class": 5,
            "source_test_manifest": str((EXP3_RUN / "test_manifest_label_free.csv").relative_to(ROOT)),
            "source_test_manifest_sha256": sha256(EXP3_RUN / "test_manifest_label_free.csv"),
            "label_free_subset_manifest_sha256": sha256(manifest_path),
            "test_targets_opened_after_predictions_saved": True,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
        "baseline_before_class5_registration": {},
        "ewc_plus_replay": {},
        "replay_only_control": {},
        "runtime_seconds": float(time.perf_counter() - started),
    }
    base_pred = scored.baseline_classes_3_prediction.to_numpy(dtype=np.int64)
    old_mask = np.isin(y, OLD_CLASS_IDS)
    metrics["baseline_before_class5_registration"] = {
        "four_class_metrics": report_metrics(y, base_pred, seed=90210),
        "old_class_accuracy": float(accuracy_score(y[old_mask], base_pred[old_mask])),
        "new_class_5_recall": 0.0,
        "note": "No class-5 prototype is present before registration; class 5 is unrecognizable by design.",
    }
    for seed, name, prediction_column in (
        (90211, "ewc_plus_replay", "ewc_replay_prediction"),
        (90212, "replay_only_control", "replay_only_control_prediction"),
    ):
        pred = scored[prediction_column].to_numpy(dtype=np.int64)
        metrics[name] = {
            "four_class_metrics": report_metrics(y, pred, seed=seed),
            "old_class_accuracy": float(accuracy_score(y[old_mask], pred[old_mask])),
            "old_class_accuracy_delta_vs_baseline": float(accuracy_score(y[old_mask], pred[old_mask]) - accuracy_score(y[old_mask], base_pred[old_mask])),
        }
    metrics["ewc_vs_replay_old_accuracy_difference"] = float(
        metrics["ewc_plus_replay"]["old_class_accuracy"] - metrics["replay_only_control"]["old_class_accuracy"]
    )

    # Retain the existing dashboard schema while replacing the 40-image pilot
    # continual result with this larger held-out evaluation.
    summary_path = OUT / "raresight_module_evaluation.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    summary["continual"] = metrics
    summary["continual"]["ewc_replay"] = {
        **metrics["ewc_plus_replay"]["four_class_metrics"],
        "old_class_accuracy": metrics["ewc_plus_replay"]["old_class_accuracy"],
        "old_class_accuracy_delta_vs_before": metrics["ewc_plus_replay"]["old_class_accuracy_delta_vs_baseline"],
        "four_class_balanced_accuracy": metrics["ewc_plus_replay"]["four_class_metrics"]["balanced_accuracy"],
        "four_class_macro_f1": metrics["ewc_plus_replay"]["four_class_metrics"]["macro_f1"],
        "per_class_recall": {k: v["recall"] for k, v in metrics["ewc_plus_replay"]["four_class_metrics"]["per_class_recall"].items()},
        "confusion_matrix_labels_0_3_5_7": metrics["ewc_plus_replay"]["four_class_metrics"]["confusion_matrix_true_rows_predicted_columns"],
    }
    summary["continual"]["replay_only_control"] = {
        **metrics["replay_only_control"]["four_class_metrics"],
        "old_class_accuracy": metrics["replay_only_control"]["old_class_accuracy"],
        "old_class_accuracy_delta_vs_before": metrics["replay_only_control"]["old_class_accuracy_delta_vs_baseline"],
        "four_class_balanced_accuracy": metrics["replay_only_control"]["four_class_metrics"]["balanced_accuracy"],
        "four_class_macro_f1": metrics["replay_only_control"]["four_class_metrics"]["macro_f1"],
        "per_class_recall": {k: v["recall"] for k, v in metrics["replay_only_control"]["four_class_metrics"]["per_class_recall"].items()},
        "confusion_matrix_labels_0_3_5_7": metrics["replay_only_control"]["four_class_metrics"]["confusion_matrix_true_rows_predicted_columns"],
    }
    summary["continual"]["known_class_accuracy_before"] = metrics["baseline_before_class5_registration"]["old_class_accuracy"]
    summary["continual"]["test_images"] = metrics["evaluation"]["sample_size"]
    summary["continual"]["evaluation"] = metrics["evaluation"]
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (OUT / "raresight_continual_metrics_600.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    predictions.merge(targets, on=["sample_id", "sample_index"], validate="one_to_one").to_csv(
        OUT / "raresight_ewc_test_scored_600.csv", index=False
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
