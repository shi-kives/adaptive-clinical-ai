"""Validation-calibrated uncertainty triage for PathMNIST.

Labels are intentionally absent from inference and ranking functions. The
validation labels are used only to calibrate the ACCEPT cutoff; test labels are
loaded only after signals, OOD cutoff, and action thresholds are frozen.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import chromadb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

from osr import (
    apply_class_conditional_osr,
    calibrate_class_conditional_thresholds,
    distance_matrix_from_signals,
)


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_ROOT = EXPERIMENT_ROOT.parent / "01_annotation" / "results" / "manifests"
DEFAULT_ERROR_CAP = 0.05
DEFAULT_OOD_PERCENTILE = 95.0


class ImageOnlyManifestDataset(Dataset):
    """Return only transformed image tensors and sample indices, never labels."""

    def __init__(self, base_dataset, sample_indices, transform):
        self.images = base_dataset.base.imgs
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, position):
        index = int(self.sample_indices[position])
        image = np.asarray(self.images[index])
        return self.transform(image=image)["image"], index


def _load_raresight_modules(raresight_root):
    """Load RareSight's source package without requiring an editable install."""
    root = Path(raresight_root).resolve()
    source = root / "src"
    if not source.is_dir():
        raise FileNotFoundError(f"RareSight source directory not found: {source}")
    if "raresight" not in sys.modules:
        package = ModuleType("raresight")
        package.__path__ = [str(source)]
        package.__package__ = "raresight"
        sys.modules["raresight"] = package
    else:
        package = sys.modules["raresight"]
        package_path = list(getattr(package, "__path__", []))
        if str(source) not in package_path:
            package_path.insert(0, str(source))
            package.__path__ = package_path
    datasets = importlib.import_module("raresight.data.datasets")
    preprocessing = importlib.import_module("raresight.data.preprocessing")
    models = importlib.import_module("raresight.models.embedding_generator")
    retriever = importlib.import_module("raresight.retrieval.retriever")
    confidence = importlib.import_module("raresight.uncertainty.confidence")
    return datasets, preprocessing, models, retriever, confidence


def _load_model(checkpoint_path, embedding_generator, device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model = embedding_generator(
        backbone=config.get("backbone", "efficientnet_b3"),
        embed_dim=int(config.get("embed_dim", 128)),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


def _embed_manifest_rows(model, base_dataset, sample_indices, transform, device, batch_size):
    image_dataset = ImageOnlyManifestDataset(base_dataset, sample_indices, transform)
    loader = DataLoader(
        image_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    embedding_batches = []
    returned_indices = []
    with torch.inference_mode():
        for images, indices in loader:
            embeddings = model(images.to(device, non_blocking=True))
            if embeddings.ndim != 2 or not torch.isfinite(embeddings).all():
                raise ValueError("Embedding model returned invalid embeddings")
            embedding_batches.append(embeddings.float().cpu().numpy())
            returned_indices.extend(indices.numpy().astype(np.int64).tolist())
    expected_indices = np.asarray(sample_indices, dtype=np.int64).tolist()
    if returned_indices != expected_indices:
        raise RuntimeError("DataLoader changed manifest sample order")
    if not embedding_batches:
        raise ValueError("Cannot embed an empty manifest")
    return np.concatenate(embedding_batches, axis=0)


def _build_ephemeral_retrieval(train_embeddings, train_manifest):
    """Build existing RareSight collection schema from manifest train rows."""
    client = chromadb.EphemeralClient()
    prototype_collection = client.get_or_create_collection(
        name="prototypes", metadata={"hnsw:space": "l2"}
    )
    support_collection = client.get_or_create_collection(
        name="support_images", metadata={"hnsw:space": "l2"}
    )
    # Chroma's in-memory client may reuse its system during a Python process.
    for collection in (prototype_collection, support_collection):
        existing_ids = collection.get(include=[])["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)

    train_classes = sorted(train_manifest["class_id"].astype(int).unique().tolist())
    train_labels = train_manifest["class_id"].to_numpy(dtype=np.int64)
    prototype_vectors = {
        int(class_id): train_embeddings[train_labels == class_id].mean(axis=0).astype(np.float32)
        for class_id in train_classes
    }
    prototypes = np.stack([prototype_vectors[class_id] for class_id in train_classes])
    class_documents = [str(class_id) for class_id in train_classes]
    prototype_collection.upsert(
        ids=[f"prototype_{class_id}" for class_id in class_documents],
        embeddings=prototypes.tolist(),
        documents=class_documents,
        metadatas=[{"class_id": int(class_id)} for class_id in train_classes],
    )
    sample_indices = train_manifest["sample_index"].to_numpy(dtype=np.int64)
    support_collection.upsert(
        ids=[f"train_{int(index)}" for index in sample_indices],
        embeddings=np.asarray(train_embeddings, dtype=np.float32).tolist(),
        documents=class_documents_for_rows(train_labels),
        metadatas=[
            {"class_id": int(class_id), "sample_index": int(index)}
            for class_id, index in zip(train_labels, sample_indices)
        ],
    )
    return client, prototype_collection, support_collection, train_classes, prototype_vectors


def class_documents_for_rows(labels):
    return [str(int(label)) for label in labels]


def collect_split_signals(
    *,
    config_name,
    split,
    model,
    base_dataset_class,
    transform_factory,
    run_inference,
    compute_margin,
    compute_retrieval_agreement,
    prototype_collection,
    support_collection,
    batch_size,
    device,
    prototype_vectors=None,
    manifest_path=None,
):
    """Infer on manifest rows; this function receives no ground-truth labels."""
    manifest_path = Path(manifest_path) if manifest_path is not None else MANIFEST_ROOT / config_name / f"{split}.csv"
    identifiers = pd.read_csv(manifest_path, usecols=["sample_id", "sample_index"])
    if (identifiers.empty or identifiers["sample_index"].duplicated().any()
            or identifiers["sample_id"].duplicated().any()):
        raise ValueError(f"{manifest_path} is empty or has duplicate sample IDs/indices")
    base_dataset = base_dataset_class(split=split, transform=None)
    transform = transform_factory("path", "test")
    embeddings = _embed_manifest_rows(
        model,
        base_dataset,
        identifiers["sample_index"].to_numpy(dtype=np.int64),
        transform,
        device,
        batch_size,
    )

    records = []
    for row, embedding in enumerate(embeddings):
        inference = run_inference(
            query_emb_np=embedding,
            proto_collection=prototype_collection,
            support_collection=support_collection,
            n_similar=5,
        )
        prediction = str(inference["prediction"])
        similar_cases = inference.get("similar_cases", [])
        scores = inference["all_class_scores"]
        prototype_distances = None
        if prototype_vectors is not None:
            prototype_distances = {
                str(class_id): float(np.sum((embedding - prototype) ** 2, dtype=np.float64))
                for class_id, prototype in sorted(prototype_vectors.items())
            }
            nearest_class = min(prototype_distances, key=prototype_distances.get)
            if int(nearest_class) != int(prediction):
                raise RuntimeError("Squared-L2 distances and Chroma prototype predictions disagree")
        margin = float(compute_margin(scores))
        agreement = float(compute_retrieval_agreement(prediction, similar_cases))
        records.append({
            "sample_id": str(identifiers.iloc[row]["sample_id"]),
            "sample_index": int(identifiers.iloc[row]["sample_index"]),
            "model_prediction": int(prediction),
            "confidence": float(inference["confidence"]),
            "margin": margin,
            # RareSight's Chroma L2 space returns squared Euclidean distance.
            "nearest_prototype_distance": float(inference["min_distance"]),
            "prototype_distances": json.dumps(prototype_distances, allow_nan=False) if prototype_distances is not None else None,
            "retrieval_prediction": (
                int(inference["retrieval_majority"])
                if inference.get("retrieval_majority") is not None else None
            ),
            "retrieval_agreement": agreement,
            "prototype_retrieval_agrees": inference.get("agrees"),
            "retrieved_supports": json.dumps(similar_cases, allow_nan=False),
        })
    return pd.DataFrame(records), manifest_path


def prepare_inference_runtime(*, config_name, checkpoint_path, raresight_root, batch_size=8):
    """Load a checkpoint and build its prototype/support reference index."""
    datasets, preprocessing, models, retriever, confidence = _load_raresight_modules(raresight_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = _load_model(checkpoint_path, models.EmbeddingGenerator, device)
    train_manifest_path = MANIFEST_ROOT / config_name / "train.csv"
    train_manifest = pd.read_csv(train_manifest_path, usecols=["class_id", "sample_index"])
    train_classes = sorted(train_manifest["class_id"].astype(int).unique().tolist())
    checkpoint_classes = sorted(int(value) for value in checkpoint.get("selected_classes", train_classes))
    if checkpoint_classes != train_classes:
        raise ValueError(f"Checkpoint classes {checkpoint_classes} do not match train manifest {train_classes}")
    if train_manifest["sample_index"].duplicated().any():
        raise ValueError("Training manifest contains duplicate sample indices")
    train_base = datasets.PathMNISTDataset(split="train", transform=None)
    transform = preprocessing.get_transform("path", "test")
    train_embeddings = _embed_manifest_rows(
        model, train_base,
        train_manifest["sample_index"].to_numpy(dtype=np.int64),
        transform, device, batch_size,
    )
    client, prototype_collection, support_collection, class_ids, prototype_vectors = _build_ephemeral_retrieval(
        train_embeddings, train_manifest
    )
    return {
        "config_name": config_name,
        "checkpoint": checkpoint,
        "model": model,
        "datasets": datasets,
        "preprocessing": preprocessing,
        "retriever": retriever,
        "confidence": confidence,
        "device": device,
        "client": client,
        "prototype_collection": prototype_collection,
        "support_collection": support_collection,
        "class_ids": class_ids,
        "prototype_vectors": prototype_vectors,
        "batch_size": int(batch_size),
    }


def infer_with_runtime(runtime, *, split, manifest_path=None):
    """Return label-free RareSight signals for a manifest using a prepared model."""
    return collect_split_signals(
        config_name=runtime["config_name"],
        split=split,
        model=runtime["model"],
        base_dataset_class=runtime["datasets"].PathMNISTDataset,
        transform_factory=runtime["preprocessing"].get_transform,
        run_inference=runtime["retriever"].run_inference,
        compute_margin=runtime["confidence"].compute_margin,
        compute_retrieval_agreement=runtime["confidence"].compute_retrieval_agreement,
        prototype_collection=runtime["prototype_collection"],
        support_collection=runtime["support_collection"],
        batch_size=runtime["batch_size"],
        device=runtime["device"],
        prototype_vectors=runtime["prototype_vectors"],
        manifest_path=manifest_path,
    )


def _annotate_uncertainty(signals, distance_threshold, distance_flag, overall_uncertainty):
    output = signals.copy()
    flags, levels, scores, reasons = [], [], [], []
    for row in output.itertuples(index=False):
        if getattr(row, "osr_prediction", None) == "UNKNOWN":
            flags.append(True)
            levels.append("OSR_UNKNOWN")
            scores.append(np.nan)
            reasons.append(json.dumps([row.osr_reason], allow_nan=False))
            continue
        far = bool(distance_flag(row.nearest_prototype_distance, distance_threshold))
        result = overall_uncertainty(
            confidence=row.confidence,
            margin=row.margin,
            distance_flag=far,
            retrieval_agreement=row.retrieval_agreement,
            agrees=row.prototype_retrieval_agrees,
        )
        flags.append(far)
        levels.append(result["level"])
        scores.append(int(result["score"]))
        reasons.append(json.dumps(result["reasons"], allow_nan=False))
    output["ood_flag"] = flags
    output["uncertainty_level"] = levels
    output["uncertainty_score"] = scores
    output["uncertainty_reasons"] = reasons
    return output


def _labels_for_signals(manifest_path, signals):
    labels = pd.read_csv(manifest_path, usecols=["sample_id", "class_id"])
    if labels["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample IDs in {manifest_path}")
    lookup = labels.set_index("sample_id")["class_id"]
    ids = signals["sample_id"].astype(str)
    if set(lookup.index.astype(str)) != set(ids):
        raise ValueError(f"Manifest label IDs do not match inferred IDs: {manifest_path}")
    return np.asarray([int(lookup.loc[sample_id]) for sample_id in ids], dtype=np.int64)


def calibrate_policy(validation_signals, validation_labels, error_cap=DEFAULT_ERROR_CAP):
    """Pick the largest uncertainty-score cutoff meeting validation risk cap."""
    if not 0 <= error_cap < 1:
        raise ValueError("error_cap must be in [0, 1)")
    labels = np.asarray(validation_labels, dtype=np.int64)
    predictions = validation_signals["model_prediction"].to_numpy(dtype=np.int64)
    scores = validation_signals["uncertainty_score"].to_numpy(dtype=np.int64)
    if len(labels) != len(predictions) or len(labels) == 0:
        raise ValueError("Validation labels and predictions must be non-empty and aligned")

    best_cutoff = -1
    best_count = 0
    best_error = None
    for cutoff in sorted(set(scores.tolist())):
        accepted = scores <= cutoff
        accepted_count = int(accepted.sum())
        if accepted_count == 0:
            continue
        error = float(np.mean(predictions[accepted] != labels[accepted]))
        if error <= error_cap and accepted_count > best_count:
            best_cutoff, best_count, best_error = int(cutoff), accepted_count, error
    return {
        "accepted_error_cap": float(error_cap),
        "accept_score_max": int(best_cutoff),
        "validation_accept_count": int(best_count),
        "validation_count": int(len(labels)),
        "validation_coverage": float(best_count / len(labels)),
        "validation_accepted_error": best_error,
        "defer_score_min": int(max(2, best_cutoff + 2)),
        "acceptance_rule": "largest integer uncertainty-score cutoff with validation accepted error <= cap",
        "action_rule": "score <= accept cutoff: ACCEPT; score >= defer cutoff: DEFER; otherwise REVIEW",
    }


def apply_policy(signals, policy):
    output = signals.copy()
    accept_cutoff = int(policy["accept_score_max"])
    defer_cutoff = int(policy["defer_score_min"])
    decisions, display_predictions = [], []
    for row in output.itertuples(index=False):
        prediction = int(row.model_prediction)
        if getattr(row, "osr_prediction", None) == "UNKNOWN":
            decisions.append("DEFER")
            display_predictions.append(None)
            continue
        score = int(row.uncertainty_score)
        if score <= accept_cutoff:
            decisions.append("ACCEPT")
            display_predictions.append(int(prediction))
        elif score >= defer_cutoff:
            decisions.append("DEFER")
            display_predictions.append(None)
        else:
            decisions.append("REVIEW")
            display_predictions.append(int(prediction))
    output["decision"] = decisions
    output["display_prediction"] = display_predictions
    return output


def _selective_metrics(y_true, y_pred, accepted, class_ids):
    accepted_true = y_true[accepted]
    accepted_pred = y_pred[accepted]
    matrix = confusion_matrix(accepted_true, accepted_pred, labels=class_ids)
    if len(accepted_true):
        recall_values = recall_score(accepted_true, accepted_pred, labels=class_ids,
                                     average=None, zero_division=0)
        selective_accuracy = float(accuracy_score(accepted_true, accepted_pred))
        balanced = float(balanced_accuracy_score(accepted_true, accepted_pred))
        macro_f1 = float(f1_score(
            accepted_true, accepted_pred, labels=class_ids, average="macro", zero_division=0
        ))
        selective_risk = float(1.0 - selective_accuracy)
        class_support = {int(c): int(np.sum(accepted_true == c)) for c in class_ids}
        per_class_recall = {
            str(c): (float(v) if class_support[int(c)] else None)
            for c, v in zip(class_ids, recall_values)
        }
    else:
        selective_accuracy = balanced = macro_f1 = selective_risk = None
        per_class_recall = {str(c): None for c in class_ids}
    return {
        "n_total": int(len(y_true)),
        "n_accepted": int(accepted.sum()),
        "coverage": float(accepted.mean()) if len(accepted) else 0.0,
        "selective_accuracy": selective_accuracy,
        "selective_risk": selective_risk,
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1,
        "per_class_recall": per_class_recall,
        "class_labels": [int(c) for c in class_ids],
        "confusion_matrix_accepted": matrix.tolist(),
    }


def evaluate_policy(predictions, manifest_path, class_ids):
    """Load labels after decisions are frozen, then write quality/workload metrics."""
    labels = _labels_for_signals(manifest_path, predictions)
    predicted = predictions["model_prediction"].to_numpy(dtype=np.int64)
    decisions = predictions["decision"].to_numpy()
    accepted = decisions == "ACCEPT"
    n_total = len(labels)
    metrics = _selective_metrics(labels, predicted, accepted, class_ids)
    metrics.update({
        "overall_accuracy": float(accuracy_score(labels, predicted)),
        "overall_balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "overall_macro_f1": float(f1_score(
            labels, predicted, labels=class_ids, average="macro", zero_division=0
        )),
        "overall_confusion_matrix": confusion_matrix(labels, predicted, labels=class_ids).tolist(),
    })
    metrics.update({
        "review_count": int(np.sum(decisions == "REVIEW")),
        "review_rate": float(np.mean(decisions == "REVIEW")),
        "defer_count": int(np.sum(decisions == "DEFER")),
        "defer_rate": float(np.mean(decisions == "DEFER")),
        "automatic_accept_count": int(np.sum(accepted)),
    })
    if "osr_prediction" in predictions:
        osr_unknown = predictions["osr_prediction"].eq("UNKNOWN").to_numpy()
        actual_unknown = ~np.isin(labels, np.asarray(class_ids, dtype=np.int64))
        known_mask = ~actual_unknown
        metrics["osr"] = {
            "predicted_unknown_count": int(osr_unknown.sum()),
            "known_false_reject_rate": (
                float(np.mean(osr_unknown[known_mask])) if known_mask.any() else None
            ),
            "unknown_recall": (
                float(np.mean(osr_unknown[actual_unknown])) if actual_unknown.any() else None
            ),
            "unknown_precision": (
                float(np.sum(osr_unknown & actual_unknown) / osr_unknown.sum())
                if osr_unknown.any() else None
            ),
            "actual_unknown_count": int(actual_unknown.sum()),
        }
    action_counts = {action: int(np.sum(decisions == action)) for action in ("ACCEPT", "REVIEW", "DEFER")}
    metrics["action_counts"] = action_counts

    curve_rows = []
    scores = pd.to_numeric(predictions["uncertainty_score"], errors="coerce").to_numpy(dtype=np.float64)
    osr_known = (
        predictions["osr_prediction"].ne("UNKNOWN").to_numpy()
        if "osr_prediction" in predictions else np.ones(len(predictions), dtype=bool)
    )
    for cutoff in [-1] + sorted(set(scores.tolist())):
        if np.isnan(cutoff):
            continue
        mask = osr_known & np.isfinite(scores) & (scores <= cutoff)
        curve = _selective_metrics(labels, predicted, mask, class_ids)
        curve_rows.append({"score_cutoff": int(cutoff), **curve})
    return metrics, pd.DataFrame(curve_rows)


def record_feedback(feedback_path, *, sample_id, model_prediction, uncertainty_score, reasons, decision, clinician_label=None, notes=""):
    """Append an audit record; feedback never updates model weights or prototypes."""
    if decision not in {"ACCEPT", "REVIEW", "DEFER"}:
        raise ValueError("decision must be ACCEPT, REVIEW, or DEFER")
    path = Path(feedback_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "sample_id": str(sample_id),
        "model_prediction": int(model_prediction),
        "uncertainty_score": int(uncertainty_score),
        "uncertainty_reasons": list(reasons),
        "decision": decision,
        "clinician_label": None if clinician_label is None else int(clinician_label),
        "reviewer_notes": str(notes),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def run_experiment(
    *,
    config_name,
    checkpoint_path,
    raresight_root,
    output_root,
    error_cap=DEFAULT_ERROR_CAP,
    ood_percentile=DEFAULT_OOD_PERCENTILE,
    batch_size=8,
):
    if config_name not in {"classes_3", "classes_7", "classes_9"}:
        raise ValueError("config_name must be classes_3, classes_7, or classes_9")
    if not 0 < ood_percentile < 100:
        raise ValueError("ood_percentile must be between 0 and 100")
    datasets, preprocessing, models, retriever, confidence = _load_raresight_modules(raresight_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = _load_model(checkpoint_path, models.EmbeddingGenerator, device)

    train_manifest = pd.read_csv(MANIFEST_ROOT / config_name / "train.csv", usecols=["class_id", "sample_index"])
    train_classes = sorted(train_manifest["class_id"].astype(int).unique().tolist())
    checkpoint_classes = sorted(int(value) for value in checkpoint.get("selected_classes", train_classes))
    if checkpoint_classes != train_classes:
        raise ValueError(f"Checkpoint classes {checkpoint_classes} do not match train manifest {train_classes}")
    if train_manifest["sample_index"].duplicated().any():
        raise ValueError("Training manifest contains duplicate sample indices")

    train_base = datasets.PathMNISTDataset(split="train", transform=None)
    transform = preprocessing.get_transform("path", "test")
    train_embeddings = _embed_manifest_rows(
        model,
        train_base,
        train_manifest["sample_index"].to_numpy(dtype=np.int64),
        transform,
        device,
        batch_size,
    )
    _client, prototype_collection, support_collection, class_ids, prototype_vectors = _build_ephemeral_retrieval(
        train_embeddings, train_manifest
    )

    validation_raw, validation_manifest = collect_split_signals(
        config_name=config_name, split="val", model=model,
        base_dataset_class=datasets.PathMNISTDataset,
        transform_factory=preprocessing.get_transform,
        run_inference=retriever.run_inference,
        compute_margin=confidence.compute_margin,
        compute_retrieval_agreement=confidence.compute_retrieval_agreement,
        prototype_collection=prototype_collection, support_collection=support_collection,
        batch_size=batch_size, device=device, prototype_vectors=prototype_vectors,
    )
    validation_distances = validation_raw["nearest_prototype_distance"].to_numpy(dtype=np.float64)
    distance_threshold = float(np.percentile(validation_distances, ood_percentile))
    validation_osr_policy = calibrate_class_conditional_thresholds(
        distance_matrix_from_signals(validation_raw, class_ids),
        _labels_for_signals(validation_manifest, validation_raw),
        class_ids,
    )
    validation_signals = _annotate_uncertainty(
        validation_raw, distance_threshold, confidence.distance_flag, confidence.overall_uncertainty
    )
    validation_labels = _labels_for_signals(validation_manifest, validation_signals)
    policy = calibrate_policy(validation_signals, validation_labels, error_cap=error_cap)
    policy.update({
        "config": config_name,
        "checkpoint": str(checkpoint_path),
        "ood_distance_threshold": distance_threshold,
        "ood_threshold_percentile": float(ood_percentile),
        "distance_metric": "RareSight Chroma L2 (squared Euclidean distance)",
        "base_uncertainty": "RareSight overall_uncertainty: HIGH=0 weak signals, MEDIUM=1, LOW=2+",
        "base_signal_thresholds": {
            "confidence_below": 0.5,
            "margin_below": 0.2,
            "retrieval_agreement_below": 0.4,
        },
        "validation_ood_distance_percentile": float(ood_percentile),
        "osr": validation_osr_policy,
        "osr_action_rule": "OSR UNKNOWN -> immediate DEFER; OSR KNOWN -> existing uncertainty policy unchanged",
    })

    output_dir = Path(output_root) / config_name
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_osr_signals = _annotate_uncertainty(
        apply_class_conditional_osr(validation_raw, validation_osr_policy),
        distance_threshold, confidence.distance_flag, confidence.overall_uncertainty,
    )
    validation_osr_signals.to_csv(output_dir / "validation_signals.csv", index=False)
    (output_dir / "calibrated_policy.json").write_text(
        json.dumps(policy, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Test labels have not been read: obtain test predictions and freeze actions.
    test_raw, test_manifest = collect_split_signals(
        config_name=config_name, split="test", model=model,
        base_dataset_class=datasets.PathMNISTDataset,
        transform_factory=preprocessing.get_transform,
        run_inference=retriever.run_inference,
        compute_margin=confidence.compute_margin,
        compute_retrieval_agreement=confidence.compute_retrieval_agreement,
        prototype_collection=prototype_collection, support_collection=support_collection,
        batch_size=batch_size, device=device, prototype_vectors=prototype_vectors,
    )
    test_signals = _annotate_uncertainty(
        apply_class_conditional_osr(test_raw, validation_osr_policy),
        distance_threshold, confidence.distance_flag, confidence.overall_uncertainty,
    )
    test_decisions = apply_policy(test_signals, policy)
    # Persist label-free per-case outputs before opening the test labels.
    test_decisions.to_csv(output_dir / "test_decisions.csv", index=False)

    metrics, risk_coverage = evaluate_policy(test_decisions, test_manifest, class_ids)
    risk_coverage.to_csv(output_dir / "test_risk_coverage.csv", index=False)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Run validation-calibrated PathMNIST deferral")
    parser.add_argument("--config", choices=("classes_3", "classes_7", "classes_9"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--raresight-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ROOT / "results")
    parser.add_argument("--error-cap", type=float, default=DEFAULT_ERROR_CAP)
    parser.add_argument("--ood-percentile", type=float, default=DEFAULT_OOD_PERCENTILE)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    result = run_experiment(
        config_name=args.config,
        checkpoint_path=args.checkpoint,
        raresight_root=args.raresight_root,
        output_root=args.output_root,
        error_cap=args.error_cap,
        ood_percentile=args.ood_percentile,
        batch_size=args.batch_size,
    )
    print(f"Saved deferral outputs to {result}")


if __name__ == "__main__":
    main()
