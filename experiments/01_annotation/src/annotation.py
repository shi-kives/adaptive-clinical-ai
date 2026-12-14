import argparse
import json
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from raresight.data.datasets import PathMNISTDataset
from raresight.data.preprocessing import get_transform
from raresight.models.embedding_generator import EmbeddingGenerator
from raresight.retrieval.retriever import run_inference
from raresight.uncertainty.confidence import compute_margin, compute_retrieval_agreement


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_ROOT = EXPERIMENT_ROOT / "results" / "manifests"
DEFAULT_BUDGETS = (5, 10, 30, 50, 100, 200, 500)
STRATEGIES = (
    "random",
    "diversity",
    "prototype_retrieval_disagreement",
    "margin",
    "ood",
    "hybrid",
)


class ImageOnlyManifestDataset(Dataset):
    """Expose only transformed images and indices from a labelled base split."""

    def __init__(self, base_dataset, sample_indices, transform):
        self.images = base_dataset.base.imgs
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, position):
        sample_index = int(self.sample_indices[position])
        image = np.asarray(self.images[sample_index])
        image_tensor = self.transform(image=image)["image"]
        return image_tensor, sample_index


def _embed_manifest_rows(model, base_dataset, sample_indices, transform, device, batch_size):
    image_dataset = ImageOnlyManifestDataset(base_dataset, sample_indices, transform)
    loader = DataLoader(
        image_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    batches = []
    returned_indices = []
    model.eval()
    with torch.inference_mode():
        for images, indices in loader:
            embeddings = model(images.to(device, non_blocking=True))
            if embeddings.ndim != 2 or not torch.isfinite(embeddings).all():
                raise ValueError("Embedding model returned invalid embeddings.")
            batches.append(embeddings.float().cpu().numpy())
            returned_indices.extend(indices.numpy().astype(np.int64).tolist())

    if returned_indices != np.asarray(sample_indices, dtype=np.int64).tolist():
        raise RuntimeError("DataLoader changed manifest sample order.")
    if not batches:
        raise ValueError("Manifest contains no samples to embed.")
    return np.concatenate(batches, axis=0)


def load_checkpoint(checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model = EmbeddingGenerator(
        backbone=config.get("backbone", "efficientnet_b3"),
        embed_dim=int(config.get("embed_dim", 128)),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


def build_retrieval_collections(train_embeddings, train_classes, sample_indices, sample_classes):
    """Build RareSight's existing retrieval interface from sampled train images."""
    client = chromadb.EphemeralClient()
    prototype_collection = client.create_collection(
        name="prototypes", metadata={"hnsw:space": "l2"}
    )
    support_collection = client.create_collection(
        name="support_images", metadata={"hnsw:space": "l2"}
    )

    prototype_embeddings = []
    for class_id in train_classes:
        class_mask = sample_classes == class_id
        prototype_embeddings.append(train_embeddings[class_mask].mean(axis=0))
    prototype_embeddings = np.asarray(prototype_embeddings, dtype=np.float32)
    class_documents = [str(int(class_id)) for class_id in train_classes]
    prototype_collection.upsert(
        ids=[f"prototype_{class_id}" for class_id in class_documents],
        embeddings=prototype_embeddings.tolist(),
        documents=class_documents,
        metadatas=[{"class_id": int(class_id)} for class_id in train_classes],
    )

    support_documents = [str(int(class_id)) for class_id in sample_classes]
    support_collection.upsert(
        ids=[f"train_{int(index)}" for index in sample_indices],
        embeddings=train_embeddings.tolist(),
        documents=support_documents,
        metadatas=[
            {"class_id": int(class_id), "sample_index": int(index)}
            for class_id, index in zip(sample_classes, sample_indices)
        ],
    )
    return client, prototype_collection, support_collection, prototype_embeddings


def _rank_percentile(values):
    return pd.Series(np.asarray(values, dtype=np.float64)).rank(method="average", pct=True).to_numpy()


def random_ranking(n_samples, seed=42):
    return np.random.default_rng(seed).permutation(n_samples)


def diversity_ranking(embeddings, sample_indices):
    """Greedy Euclidean farthest-first order, seeded nearest the test centroid."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    sample_indices = np.asarray(sample_indices, dtype=np.int64)
    if embeddings.ndim != 2 or len(embeddings) != len(sample_indices):
        raise ValueError("Embeddings and sample indices must align.")
    if len(embeddings) == 0:
        return np.asarray([], dtype=np.int64)

    centroid = embeddings.mean(axis=0)
    centroid_distances = np.linalg.norm(embeddings - centroid, axis=1)
    closest = np.flatnonzero(np.isclose(centroid_distances, centroid_distances.min()))
    first = int(closest[np.argmin(sample_indices[closest])])

    ranking = [first]
    min_distances = np.linalg.norm(embeddings - embeddings[first], axis=1)
    min_distances[first] = -np.inf
    while len(ranking) < len(embeddings):
        maximum = np.max(min_distances)
        tied = np.flatnonzero(np.isclose(min_distances, maximum, rtol=0.0, atol=1e-12))
        next_index = int(tied[np.argmin(sample_indices[tied])])
        ranking.append(next_index)
        distance_to_next = np.linalg.norm(embeddings - embeddings[next_index], axis=1)
        min_distances = np.minimum(min_distances, distance_to_next)
        min_distances[ranking] = -np.inf
    return np.asarray(ranking, dtype=np.int64)


def build_rankings(signals, seed=42):
    """Return complete rankings as row positions; this function accepts no labels."""
    required = {
        "sample_index",
        "prototype_margin",
        "ood_score",
        "prototype_retrieval_disagreement",
    }
    missing = required.difference(signals.columns)
    if missing:
        raise ValueError(f"Prediction signals are missing columns: {sorted(missing)}")
    if "class_id" in signals.columns or "label" in signals.columns:
        raise ValueError("Ground-truth labels must not be passed to ranking functions.")
    embedding_columns = sorted(
        (column for column in signals.columns if column.startswith("embedding_")),
        key=lambda column: int(column.rsplit("_", 1)[1]),
    )
    if not embedding_columns:
        raise ValueError("Prediction signals must include query embeddings for diversity ranking.")

    sample_indices = signals["sample_index"].to_numpy(dtype=np.int64)
    margin = signals["prototype_margin"].to_numpy(dtype=np.float64)
    ood_score = signals["ood_score"].to_numpy(dtype=np.float64)
    disagreement = signals["prototype_retrieval_disagreement"].to_numpy(dtype=bool)
    n_samples = len(signals)

    random_order = random_ranking(n_samples, seed)
    diversity_order = diversity_ranking(
        signals[embedding_columns].to_numpy(),
        sample_indices,
    )
    # compute_margin returns p(top 1) - p(top 2); smaller margins rank first.
    margin_order = np.lexsort((sample_indices, margin))
    ood_order = np.lexsort((sample_indices, -ood_score))
    disagreement_order = np.lexsort(
        (sample_indices, -ood_score, margin, -disagreement.astype(np.int8))
    )

    margin_uncertainty_percentile = _rank_percentile(-margin)
    ood_percentile = _rank_percentile(ood_score)
    disagreement_score = disagreement.astype(np.float64)
    hybrid_score = (
        margin_uncertainty_percentile + disagreement_score + ood_percentile
    ) / 3.0
    hybrid_order = np.lexsort((sample_indices, -hybrid_score))

    return {
        "random": random_order,
        "diversity": diversity_order,
        "prototype_retrieval_disagreement": disagreement_order,
        "margin": margin_order,
        "ood": ood_order,
        "hybrid": hybrid_order,
    }


def _safe_json(value):
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return _safe_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _write_json(path, value):
    path.write_text(json.dumps(_safe_json(value), indent=2, allow_nan=False), encoding="utf-8")


def evaluate_selective_predictions(y_true, y_pred, accepted_mask, class_ids):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    accepted_mask = np.asarray(accepted_mask, dtype=bool)
    class_ids = [int(class_id) for class_id in class_ids]
    accepted_true = y_true[accepted_mask]
    accepted_pred = y_pred[accepted_mask]
    # sklearn's confusion_matrix rejects empty input arrays. A full-population
    # deferral (for example, budget 500 on the 450-image 3-class test set) has
    # a well-defined all-zero matrix, while selective scores are undefined.
    matrix = (
        confusion_matrix(accepted_true, accepted_pred, labels=class_ids)
        if len(accepted_true)
        else np.zeros((len(class_ids), len(class_ids)), dtype=np.int64)
    )
    accepted_counts = {class_id: int((accepted_true == class_id).sum()) for class_id in class_ids}
    deferred_counts = {class_id: int((y_true[~accepted_mask] == class_id).sum()) for class_id in class_ids}

    if len(accepted_true) == 0:
        metrics = {
            "selective_accuracy": None,
            "balanced_accuracy": None,
            "macro_f1": None,
            "per_class_recall": {class_id: None for class_id in class_ids},
        }
    else:
        recalls = {}
        for row, class_id in enumerate(class_ids):
            support = int(matrix[row].sum())
            recalls[class_id] = (
                float(matrix[row, row] / support) if support else None
            )
        defined_recalls = [value for value in recalls.values() if value is not None]
        metrics = {
            "selective_accuracy": float(accuracy_score(accepted_true, accepted_pred)),
            # Average recall over classes represented among accepted ground truth.
            "balanced_accuracy": float(np.mean(defined_recalls)) if defined_recalls else None,
            "macro_f1": float(f1_score(
                accepted_true, accepted_pred, labels=class_ids, average="macro", zero_division=0
            )),
            "per_class_recall": recalls,
        }

    metrics.update({
        "accepted_count": int(accepted_mask.sum()),
        "deferred_count": int((~accepted_mask).sum()),
        "accepted_class_counts": accepted_counts,
        "deferred_class_counts": deferred_counts,
        "class_labels": class_ids,
        "confusion_matrix": matrix.tolist(),
    })
    return metrics


def _collect_signals(config_name, checkpoint_path, batch_size=8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    train_manifest_path = MANIFEST_ROOT / config_name / "train.csv"
    test_manifest_path = MANIFEST_ROOT / config_name / "test.csv"

    train_manifest = pd.read_csv(train_manifest_path, usecols=["class_id", "sample_index"])
    # Read test identifiers only here. Test class_id is reserved for evaluation below.
    test_manifest = pd.read_csv(test_manifest_path, usecols=["sample_id", "sample_index"])
    if train_manifest.empty or test_manifest.empty:
        raise ValueError(f"Empty manifest for {config_name}.")
    if train_manifest["sample_index"].duplicated().any() or test_manifest["sample_index"].duplicated().any():
        raise ValueError("Manifest sample indices must be unique within each split.")

    train_classes = sorted(train_manifest["class_id"].astype(int).unique().tolist())
    checkpoint_classes = sorted(int(value) for value in checkpoint.get("selected_classes", train_classes))
    if checkpoint_classes != train_classes:
        raise ValueError(
            f"Checkpoint classes {checkpoint_classes} do not match train manifest {train_classes}."
        )

    train_base = PathMNISTDataset(split="train", transform=None)
    test_base = PathMNISTDataset(split="test", transform=None)
    eval_transform = get_transform("path", "test")
    train_indices = train_manifest["sample_index"].to_numpy(dtype=np.int64)
    test_indices = test_manifest["sample_index"].to_numpy(dtype=np.int64)
    train_embeddings = _embed_manifest_rows(
        model, train_base, train_indices, eval_transform, device, batch_size
    )
    test_embeddings = _embed_manifest_rows(
        model, test_base, test_indices, eval_transform, device, batch_size
    )

    train_classes_for_samples = train_manifest["class_id"].to_numpy(dtype=np.int64)
    client, proto_collection, support_collection, prototype_embeddings = build_retrieval_collections(
        train_embeddings, train_classes, train_indices, train_classes_for_samples
    )

    distances = np.linalg.norm(
        test_embeddings[:, None, :] - prototype_embeddings[None, :, :], axis=2
    )
    shifted_logits = -distances - (-distances).max(axis=1, keepdims=True)
    probabilities = np.exp(shifted_logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    class_positions = probabilities.argmax(axis=1)
    predictions = np.asarray(train_classes, dtype=np.int64)[class_positions]

    rows = []
    for row_index, embedding in enumerate(test_embeddings):
        inference = run_inference(
            query_emb_np=embedding,
            proto_collection=proto_collection,
            support_collection=support_collection,
            n_similar=5,
        )
        prototype_prediction = int(inference["prediction"])
        if prototype_prediction != int(predictions[row_index]):
            raise RuntimeError("RareSight prototype and episodic distance predictions disagree.")
        class_scores = {
            str(class_id): float(probabilities[row_index, position])
            for position, class_id in enumerate(train_classes)
        }
        margin = compute_margin(class_scores)
        retrieval_prediction = inference.get("retrieval_majority")
        similar_cases = inference.get("similar_cases", [])
        retrieval_agreement = compute_retrieval_agreement(
            str(prototype_prediction), similar_cases
        )
        rows.append({
            "sample_id": str(test_manifest.iloc[row_index]["sample_id"]),
            "sample_index": int(test_indices[row_index]),
            "predicted_class": prototype_prediction,
            "confidence": float(probabilities[row_index].max()),
            "prototype_margin": float(margin),
            "ood_score": float(distances[row_index].min()),
            "retrieval_prediction": (
                int(retrieval_prediction) if retrieval_prediction is not None else None
            ),
            "retrieval_agreement": float(retrieval_agreement),
            # RareSight's current retriever returns class, distance, similarity,
            # and path metadata for each hit, but does not expose Chroma IDs.
            "retrieved_supports": json.dumps(similar_cases, allow_nan=False),
            "prototype_retrieval_disagreement": bool(
                retrieval_prediction is not None
                and int(retrieval_prediction) != prototype_prediction
            ),
            "nearest_support_distance": (
                float(similar_cases[0]["distance"]) if similar_cases else None
            ),
            **{f"class_distance_{class_id}": float(distances[row_index, pos])
               for pos, class_id in enumerate(train_classes)},
            **{f"class_probability_{class_id}": float(probabilities[row_index, pos])
               for pos, class_id in enumerate(train_classes)},
            **{f"embedding_{dim}": float(value) for dim, value in enumerate(embedding)},
        })

    signals = pd.DataFrame(rows)
    arrays = {
        "sample_indices": test_indices,
        "test_embeddings": test_embeddings.astype(np.float32),
        "train_embeddings": train_embeddings.astype(np.float32),
        "prototype_embeddings": prototype_embeddings.astype(np.float32),
        "prototype_distances": distances.astype(np.float32),
        "class_probabilities": probabilities.astype(np.float32),
        "class_ids": np.asarray(train_classes, dtype=np.int64),
    }
    return signals, arrays, train_classes, test_manifest_path


def run_deferral_experiment(
    config_name,
    checkpoint_path,
    output_root,
    budgets=DEFAULT_BUDGETS,
    seed=42,
    batch_size=8,
):
    output_dir = Path(output_root) / config_name
    output_dir.mkdir(parents=True, exist_ok=True)

    signals, arrays, class_ids, test_manifest_path = _collect_signals(
        config_name, checkpoint_path, batch_size=batch_size
    )
    if signals["sample_id"].duplicated().any():
        raise ValueError("Test sample IDs must be unique.")

    rankings = build_rankings(signals, seed=seed)
    n_samples = len(signals)
    ranking_records = {
        strategy: [
            {"sample_id": str(signals.iloc[row]["sample_id"]),
             "sample_index": int(signals.iloc[row]["sample_index"])}
            for row in order
        ]
        for strategy, order in rankings.items()
    }

    # Save prediction-only artifacts before reading test ground truth.
    signals.to_csv(output_dir / "inference_signals.csv", index=False)
    np.savez_compressed(output_dir / "inference_arrays.npz", **arrays)
    _write_json(output_dir / "rankings.json", ranking_records)

    test_labels = pd.read_csv(test_manifest_path, usecols=["sample_id", "class_id"])
    label_by_id = test_labels.set_index("sample_id")["class_id"]
    if set(label_by_id.index) != set(signals["sample_id"]):
        raise ValueError("Test label IDs do not match inference sample IDs.")
    y_true = np.asarray([int(label_by_id.loc[sample_id]) for sample_id in signals["sample_id"]])
    y_pred = signals["predicted_class"].to_numpy(dtype=np.int64)

    metric_rows = []
    confusion_records = {}
    deferred_records = {}
    for strategy, order in rankings.items():
        deferred_records[strategy] = {}
        confusion_records[strategy] = {}
        for requested_budget in budgets:
            if requested_budget < 0:
                raise ValueError("Deferral budgets cannot be negative.")
            effective_budget = min(int(requested_budget), n_samples)
            deferred_rows = order[:effective_budget]
            accepted_mask = np.ones(n_samples, dtype=bool)
            accepted_mask[deferred_rows] = False
            metrics = evaluate_selective_predictions(y_true, y_pred, accepted_mask, class_ids)
            coverage = float(accepted_mask.mean())
            metric_rows.append({
                "config": config_name,
                "strategy": strategy,
                "requested_budget": int(requested_budget),
                "deferred_count": effective_budget,
                "accepted_count": int(accepted_mask.sum()),
                "coverage": coverage,
                "deferral_percentage": float(100.0 * effective_budget / n_samples),
                "seed": int(seed),
                "metrics": json.dumps(_safe_json(metrics), allow_nan=False),
                "per_class_recall": json.dumps(_safe_json(metrics["per_class_recall"]), allow_nan=False),
                "accepted_class_counts": json.dumps(_safe_json(metrics["accepted_class_counts"]), allow_nan=False),
                "deferred_class_counts": json.dumps(_safe_json(metrics["deferred_class_counts"]), allow_nan=False),
            })
            confusion_records[strategy][str(requested_budget)] = {
                "effective_budget": effective_budget,
                "class_labels": class_ids,
                "matrix": metrics["confusion_matrix"],
            }
            deferred_records[strategy][str(requested_budget)] = [
                str(signals.iloc[row]["sample_id"]) for row in deferred_rows
            ]

    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics.csv", index=False)
    _write_json(output_dir / "confusion_matrices.json", confusion_records)
    _write_json(output_dir / "deferred_sample_ids.json", deferred_records)
    _write_json(output_dir / "run_config.json", {
        "config": config_name,
        "checkpoint": str(checkpoint_path),
        "seed": int(seed),
        "budgets": [int(value) for value in budgets],
        "strategies": list(STRATEGIES),
        "n_test_samples": n_samples,
        "ranking_label_access": False,
        "prototype_reference": "Mean of the 50 sampled training embeddings per class.",
        "retrieval_reference": "All sampled training embeddings in RareSight's L2 retrieval interface.",
        "diversity": "Euclidean farthest-first over test embeddings, seeded by the sample nearest the test-set centroid; sample index breaks ties.",
        "ood": "Minimum Euclidean distance to the fixed training-mean class prototypes; larger ranks first.",
        "margin": "Top-two probability difference from softmax(-Euclidean prototype distance); smaller ranks first.",
        "disagreement": "Prototype prediction versus RareSight retrieval majority; disagreement first, then smaller margin, then larger OOD score.",
        "hybrid": "Mean of percentile ranks for negative margin (uncertainty), binary disagreement, and OOD score; equal fixed contributions.",
        "undefined_recall": "Per-class recall is null when no accepted ground-truth examples of that class remain. Balanced accuracy averages defined class recalls only.",
        "macro_f1": "Macro F1 uses the fixed class list and zero_division=0.",
    })
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Run fixed-population selective deferral.")
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ROOT / "results" / "deferral")
    parser.add_argument("--configs", nargs="+", choices=("classes_3", "classes_7", "classes_9"),
                        default=("classes_3", "classes_7", "classes_9"))
    parser.add_argument("--budgets", nargs="+", type=int, default=DEFAULT_BUDGETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    for config_name in args.configs:
        checkpoint = args.checkpoint_root / f"{config_name}_efficientnet_b3_seed42.pt"
        output = run_deferral_experiment(
            config_name=config_name,
            checkpoint_path=checkpoint,
            output_root=args.output_root,
            budgets=args.budgets,
            seed=args.seed,
            batch_size=args.batch_size,
        )
        print(f"Saved {config_name} selective-deferral outputs to {output}")


if __name__ == "__main__":
    main()
