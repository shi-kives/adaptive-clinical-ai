"""Run the held-out PathMNIST class-5 support-selection comparison.

Selection sees only the 50 candidate embeddings and sample IDs. Validation
labels choose a strategy/budget; test labels are opened only after that choice
has been frozen. Image tensors are read in batches from the manifest image
caches, and the missing validation cache is streamed from the NPZ to a
temporary memory map to keep RAM bounded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from support_selection import DEFAULT_BUDGETS, STRATEGIES, select_support_sets

VALIDATION_ACCURACY_TOLERANCE = 0.0025


def select_operating_point(validation_reports, strategy_order=None):
    """Keep accuracy near its validation maximum, then minimize support count.

    The accuracy tolerance is 0.25 percentage points. Within that band the
    smallest support budget wins; class-5 recall and balanced accuracy break
    equal-budget ties before macro F1 and the fixed selector order.
    """
    strategy_order = strategy_order or {name: index for index, name in enumerate(STRATEGIES)}
    best_accuracy = max(
        float(report["accuracy"])
        for per_budget in validation_reports.values()
        for report in per_budget.values()
    )
    eligible = []
    for strategy, per_budget in validation_reports.items():
        for budget, report in per_budget.items():
            if float(report["accuracy"]) >= best_accuracy - VALIDATION_ACCURACY_TOLERANCE:
                eligible.append((
                    int(budget), -float(report["accuracy"]), -float(report["class_5_recall"]),
                    -float(report["balanced_accuracy"]), -float(report["macro_f1"]),
                    strategy_order[strategy], strategy,
                ))
    if not eligible:
        raise RuntimeError("No selector/budget qualified for the accuracy-tolerance rule")
    budget, _neg_accuracy, _neg_recall, _neg_balanced, _neg_f1, _order, strategy = min(eligible)
    return strategy, budget, best_accuracy


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ManifestImageCache:
    def __init__(self, directory: Path, manifest_rows: list[dict]):
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        self.indices = np.load(directory / "sample_indices.npy", mmap_mode="r")
        self.row_shape = tuple(metadata["row_shape"])
        self.dtype = np.dtype(metadata["dtype"])
        self.images = np.memmap(
            directory / "images.dat", mode="r", dtype=self.dtype,
            shape=(len(self.indices), *self.row_shape),
        )
        self.position_by_index = {int(index): pos for pos, index in enumerate(self.indices)}
        manifest_indices = {int(row["sample_index"]) for row in manifest_rows}
        if manifest_indices != set(self.position_by_index):
            raise ValueError(f"Image cache and manifest index sets differ: {directory}")

    def batches(self, rows: list[dict], batch_size: int):
        for start in range(0, len(rows), batch_size):
            selected = rows[start:start + batch_size]
            positions = [self.position_by_index[int(row["sample_index"])] for row in selected]
            yield np.asarray(self.images[positions]), selected


def _skip_exact(stream, byte_count: int) -> None:
    remaining = byte_count
    while remaining:
        chunk = stream.read(min(8 * 1024 * 1024, remaining))
        if not chunk:
            raise EOFError("Unexpected end of PathMNIST NPZ image array")
        remaining -= len(chunk)


def stream_npz_images(npz_path: Path, split: str, indices: list[int], output_path: Path):
    """Extract only requested rows from a compressed NPY member with bounded RAM."""
    if not indices:
        raise ValueError("At least one image index is required")
    with zipfile.ZipFile(npz_path) as archive:
        member = f"{split}_images.npy"
        with archive.open(member) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
            else:
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
            if fortran_order:
                raise ValueError("Expected C-order PathMNIST images")
            dtype = np.dtype(dtype)
            row_shape = tuple(shape[1:])
            row_bytes = int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize
            ordered = sorted(set(int(index) for index in indices))
            if len(ordered) != len(indices) or ordered[0] < 0 or ordered[-1] >= shape[0]:
                raise ValueError(f"Invalid or duplicate {split} image indices")
            row_for_index = {index: position for position, index in enumerate(indices)}
            output = np.memmap(output_path, mode="w+", dtype=dtype, shape=(len(indices), *row_shape))
            current_index = 0
            for index in ordered:
                _skip_exact(stream, (index - current_index) * row_bytes)
                raw = stream.read(row_bytes)
                if len(raw) != row_bytes:
                    raise EOFError(f"Could not read {split} image index {index}")
                output[row_for_index[index]] = np.frombuffer(raw, dtype=dtype).reshape(row_shape)
                current_index = index + 1
            output.flush()
    return output


def load_embedding_model(rare_sight_root: Path, checkpoint_path: Path, device: torch.device):
    sys.path.insert(0, str(rare_sight_root))
    from src.models.embedding_generator import EmbeddingGenerator

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    if config.get("backbone") != "efficientnet_b3":
        raise ValueError(f"Expected EfficientNet-B3 checkpoint, got {config.get('backbone')}")
    embed_dim = int(config.get("embed_dim", 128))
    model = EmbeddingGenerator("efficientnet_b3", embed_dim=embed_dim, pretrained=False)
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
    if state is None:
        raise ValueError("Checkpoint has no model_state_dict")
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key).removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), checkpoint, embed_dim


def embed_batches(model, batches, transform, device: torch.device, total: int, label: str):
    outputs = []
    seen = 0
    with torch.inference_mode():
        for image_batch, _rows in batches:
            tensors = [transform(image=image)["image"] for image in image_batch]
            tensor_batch = torch.stack(tensors).to(device)
            embedding = model(tensor_batch)
            if isinstance(embedding, (tuple, list)):
                embedding = embedding[0]
            if isinstance(embedding, dict):
                embedding = embedding["embedding"]
            values = embedding.detach().float().cpu().numpy()
            if values.ndim != 2 or not np.isfinite(values).all():
                raise ValueError(f"Invalid embedding output while processing {label}")
            outputs.append(values)
            seen += len(values)
            if seen == total or seen % 100 < len(values):
                print(f"{label}: {seen}/{total} embeddings", flush=True)
    result = np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
    if len(result) != total:
        raise ValueError(f"Expected {total} embeddings for {label}, got {len(result)}")
    return result


def embed_support_manifest(model, rare_sight_root: Path, support_manifest_path: Path,
                           transform, device: torch.device, batch_size: int):
    manifest = json.loads(support_manifest_path.read_text(encoding="utf-8"))
    image_rows = []
    for class_id, records in sorted(manifest["classes"].items(), key=lambda item: int(item[0])):
        for record in records:
            image_rows.append((int(class_id), rare_sight_root / "data" / "support" / f"class_{class_id}" / record["file_name"]))
    if {class_id for class_id, _ in image_rows} != set(range(9)) - {5}:
        raise ValueError("The supplied support manifest must cover the eight known classes, excluding class 5")
    results = []
    with torch.inference_mode():
        for start in range(0, len(image_rows), batch_size):
            chunk = image_rows[start:start + batch_size]
            images = []
            for _class_id, path in chunk:
                if not path.is_file():
                    raise FileNotFoundError(path)
                with Image.open(path) as image:
                    images.append(transform(image=np.asarray(image.convert("RGB")))["image"])
            tensor_batch = torch.stack(images).to(device)
            output = model(tensor_batch)
            if isinstance(output, (tuple, list)):
                output = output[0]
            if isinstance(output, dict):
                output = output["embedding"]
            results.extend(output.detach().float().cpu().numpy())
            print(f"Known support embeddings: {min(start + len(chunk), len(image_rows))}/{len(image_rows)}", flush=True)
    values = np.asarray(results, dtype=np.float32)
    prototypes = {}
    cursor = 0
    for class_id in sorted({class_id for class_id, _ in image_rows}):
        count = sum(item_class == class_id for item_class, _ in image_rows)
        prototypes[class_id] = values[cursor:cursor + count].mean(axis=0, dtype=np.float64).astype(np.float32)
        cursor += count
    return prototypes


def score(prototypes: dict[int, np.ndarray], embeddings: np.ndarray, targets: np.ndarray):
    class_ids = np.asarray(sorted(prototypes), dtype=np.int64)
    prototype_matrix = np.stack([prototypes[int(class_id)] for class_id in class_ids])
    deltas = embeddings[:, None, :] - prototype_matrix[None, :, :]
    predictions = class_ids[np.einsum("ncd,ncd->nc", deltas, deltas).argmin(axis=1)]
    confusion = np.zeros((9, 9), dtype=np.int64)
    np.add.at(confusion, (targets.astype(int), predictions.astype(int)), 1)
    diagonal = np.diag(confusion).astype(np.float64)
    true_counts = confusion.sum(axis=1).astype(np.float64)
    predicted_counts = confusion.sum(axis=0).astype(np.float64)
    recalls = np.divide(diagonal, true_counts, out=np.zeros(9), where=true_counts > 0)
    precisions = np.divide(diagonal, predicted_counts, out=np.zeros(9), where=predicted_counts > 0)
    f1 = np.divide(2 * precisions * recalls, precisions + recalls,
                   out=np.zeros(9), where=(precisions + recalls) > 0)
    accuracy = float(diagonal.sum() / max(1.0, true_counts.sum()))
    return {
        "n_queries": int(len(targets)),
        "accuracy": accuracy,
        "balanced_accuracy": float(recalls.mean()),
        "macro_f1": float(f1.mean()),
        "class_5_recall": float(recalls[5]),
        "known_class_balanced_accuracy": float(np.delete(recalls, 5).mean()),
        "per_class": {
            str(class_id): {"precision": float(precisions[class_id]), "recall": float(recalls[class_id]),
                            "f1": float(f1[class_id]), "support": int(true_counts[class_id])}
            for class_id in range(9)
        },
        "confusion_matrix": confusion.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive-root", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--rare-sight-root", type=Path, default=Path(r"C:\Users\shriya\rare-sight"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\shriya\rare-sight\results\models\best_model_efficientnet_b3_run2.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "class_5_run2")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    adaptive_root = args.adaptive_root.resolve()
    rare_sight_root = args.rare_sight_root.resolve()
    checkpoint_path = args.checkpoint.resolve()
    manifests = adaptive_root / "experiments" / "01_annotation" / "results" / "manifests" / "classes_9"
    caches = adaptive_root / "experiments" / "01_annotation" / "results" / "manifest_image_cache" / "classes_9"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    torch.set_num_threads(args.num_threads)
    device = torch.device("cpu")
    sys.path.insert(0, str(rare_sight_root))
    from src.data.preprocessing import get_transform
    transform = get_transform("path", "test")

    rows = {split: read_csv(manifests / f"{split}.csv") for split in ("train", "val")}
    candidate_rows = [row for row in rows["train"] if int(row["class_id"]) == 5]
    if len(candidate_rows) != 50:
        raise ValueError(f"Expected 50 class-5 training candidates, got {len(candidate_rows)}")
    val_rows = rows["val"]
    if len(val_rows) != 900:
        raise ValueError("Expected balanced classes_9 validation (100/class) manifest")

    for split, split_rows in rows.items():
        write_csv(output_dir / f"{split}_manifest_label_free.csv",
                  ["sample_id", "split", "sample_index"],
                  [{"sample_id": row["sample_id"], "split": split, "sample_index": row["sample_index"]}
                   for row in split_rows if split != "train" or int(row["class_id"]) == 5])
        if split == "val":
            write_csv(output_dir / f"{split}_targets.csv", ["sample_id", "class_id"],
                      [{"sample_id": row["sample_id"], "class_id": row["class_id"]} for row in split_rows])

    train_cache_rows = rows["train"]
    train_cache = ManifestImageCache(caches / "train", train_cache_rows)
    candidate_ids = [row["sample_id"] for row in candidate_rows]
    model, checkpoint, embed_dim = load_embedding_model(rare_sight_root, checkpoint_path, device)
    candidate_embeddings = embed_batches(model, train_cache.batches(candidate_rows, args.batch_size),
                                         transform, device, len(candidate_rows), "Class-5 candidate pool")
    base_prototypes = embed_support_manifest(
        model, rare_sight_root, rare_sight_root / "data" / "support_manifest.json",
        transform, device, args.batch_size,
    )

    val_cache_dir = caches / "val"
    if val_cache_dir.exists():
        val_cache = ManifestImageCache(val_cache_dir, val_rows)
        val_embeddings = embed_batches(model, val_cache.batches(val_rows, args.batch_size),
                                       transform, device, len(val_rows), "Validation queries")
    else:
        val_indices = [int(row["sample_index"]) for row in val_rows]
        with tempfile.TemporaryDirectory(prefix="pathmnist_val_rows_") as temp_dir:
            val_images = stream_npz_images(rare_sight_root / "data" / "raw" / "pathmnist_224.npz",
                                           "val", val_indices, Path(temp_dir) / "val_subset.dat")
            class TemporaryRows:
                def batches(self, selected_rows, batch_size):
                    for start in range(0, len(selected_rows), batch_size):
                        yield np.asarray(val_images[start:start + batch_size]), selected_rows[start:start + batch_size]
            val_embeddings = embed_batches(model, TemporaryRows().batches(val_rows, args.batch_size),
                                           transform, device, len(val_rows), "Validation queries")
            val_embeddings = val_embeddings.copy()
            del val_images
    val_targets = np.asarray([int(row["class_id"]) for row in val_rows], dtype=np.int64)

    selections = select_support_sets(candidate_embeddings, candidate_ids,
                                     budgets=DEFAULT_BUDGETS, seed=args.seed)
    validation_rows = []
    validation_reports = {}
    strategy_order = {name: index for index, name in enumerate(STRATEGIES)}
    for strategy in STRATEGIES:
        validation_reports[strategy] = {}
        for budget in DEFAULT_BUDGETS:
            selection = selections[strategy][str(budget)]
            selected_positions = np.asarray(selection["row_positions"], dtype=np.int64)
            prototypes = dict(base_prototypes)
            prototypes[5] = candidate_embeddings[selected_positions].mean(axis=0, dtype=np.float64).astype(np.float32)
            metrics = score(prototypes, val_embeddings, val_targets)
            validation_reports[strategy][str(budget)] = metrics
            validation_rows.append({
                "strategy": strategy, "budget": budget, "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"], "macro_f1": metrics["macro_f1"],
                "class_5_recall": metrics["class_5_recall"],
                "known_class_balanced_accuracy": metrics["known_class_balanced_accuracy"],
            })

    chosen_strategy, chosen_budget, best_validation_accuracy = select_operating_point(
        validation_reports, strategy_order
    )
    chosen_validation = validation_reports[chosen_strategy][str(chosen_budget)]
    chosen_selection = selections[chosen_strategy][str(chosen_budget)]
    final_prototypes = dict(base_prototypes)
    final_prototypes[5] = candidate_embeddings[np.asarray(chosen_selection["row_positions"], dtype=np.int64)].mean(
        axis=0, dtype=np.float64).astype(np.float32)

    # The held-out test manifest and labels are read only after the validation
    # comparison has frozen the strategy and support budget.
    test_rows = read_csv(manifests / "test.csv")
    if len(test_rows) != 1350:
        raise ValueError("Expected balanced classes_9 test manifest (150/class)")
    write_csv(output_dir / "test_manifest_label_free.csv",
              ["sample_id", "split", "sample_index"],
              [{"sample_id": row["sample_id"], "split": "test", "sample_index": row["sample_index"]}
               for row in test_rows])
    write_csv(output_dir / "test_targets.csv", ["sample_id", "class_id"],
              [{"sample_id": row["sample_id"], "class_id": row["class_id"]} for row in test_rows])
    test_cache = ManifestImageCache(caches / "test", test_rows)
    test_embeddings = embed_batches(model, test_cache.batches(test_rows, args.batch_size),
                                    transform, device, len(test_rows), "Test queries")
    test_targets = np.asarray([int(row["class_id"]) for row in test_rows], dtype=np.int64)
    test_report = score(final_prototypes, test_embeddings, test_targets)

    write_csv(output_dir / "validation_strategy_comparison.csv",
              ["strategy", "budget", "accuracy", "balanced_accuracy", "macro_f1",
               "class_5_recall", "known_class_balanced_accuracy"], validation_rows)
    (output_dir / "strategy_selections.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    (output_dir / "selected_strategy.json").write_text(json.dumps({
        "selected_strategy": chosen_strategy,
        "support_budget": chosen_budget,
        "selection_criterion": "fewest supports within 0.25 percentage points of best validation accuracy; tie-break higher accuracy, class-5 recall, balanced accuracy, macro F1, then fixed strategy order",
        "best_validation_accuracy": best_validation_accuracy,
        "selected_validation_accuracy_gap_percentage_points": 100.0 * (best_validation_accuracy - chosen_validation["accuracy"]),
        "validation_metrics": chosen_validation,
        "selected_sample_ids": chosen_selection["sample_ids"],
        "selected_row_positions": chosen_selection["row_positions"],
    }, indent=2), encoding="utf-8")
    (output_dir / "selected_strategy_test_metrics.json").write_text(json.dumps({
        "selected_strategy": chosen_strategy, "support_budget": chosen_budget,
        "test_metrics": test_report,
    }, indent=2), encoding="utf-8")
    np.savetxt(output_dir / "selected_strategy_test_confusion_matrix.csv",
               np.asarray(test_report["confusion_matrix"], dtype=np.int64), delimiter=",", fmt="%d",
               header="rows=true_class_0_to_8;columns=predicted_class_0_to_8", comments="")
    np.savez_compressed(output_dir / "embedding_cache.npz",
                        candidate_embeddings=candidate_embeddings,
                        candidate_sample_ids=np.asarray(candidate_ids),
                        base_class_ids=np.asarray(sorted(base_prototypes), dtype=np.int64),
                        base_prototypes=np.stack([base_prototypes[key] for key in sorted(base_prototypes)]),
                        validation_embeddings=val_embeddings,
                        test_embeddings=test_embeddings,
                        embed_dim=np.asarray(embed_dim, dtype=np.int64))
    config = {
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_config": checkpoint.get("config", {}),
        "split_file": str(rare_sight_root / "data" / "split.json"),
        "candidate_pool": "classes_9 train manifest, class_id=5 (50 images)",
        "validation_queries": "classes_9 val manifest (100/class; labels stored separately)",
        "test_queries": "classes_9 test manifest (150/class; labels stored separately)",
        "known_support_manifest": str(rare_sight_root / "data" / "support_manifest.json"),
        "preprocessing": "RareSight get_transform('path','test')",
        "metric_distance": "squared Euclidean distance, matching Chroma hnsw:space=l2",
        "budgets": list(DEFAULT_BUDGETS), "seed": args.seed,
        "selection_inputs": "candidate embeddings and IDs only; no labels or query embeddings",
        "selection_rule": "fewest supports within 0.25 percentage points of best validation accuracy; tie-break higher accuracy, class-5 recall, balanced accuracy, macro F1, then fixed strategy order",
        "validation_accuracy_tolerance_percentage_points": 100.0 * VALIDATION_ACCURACY_TOLERANCE,
        "batch_size": args.batch_size, "device": str(device), "num_threads": args.num_threads,
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({
        "validation_choice": {"strategy": chosen_strategy, "budget": chosen_budget,
                              "accuracy": chosen_validation["accuracy"],
                              "balanced_accuracy": chosen_validation["balanced_accuracy"],
                              "macro_f1": chosen_validation["macro_f1"],
                              "class_5_recall": chosen_validation["class_5_recall"]},
        "held_out_test": {"accuracy": test_report["accuracy"],
                          "balanced_accuracy": test_report["balanced_accuracy"],
                          "macro_f1": test_report["macro_f1"],
                          "class_5_recall": test_report["per_class"]["5"]["recall"],
                          "known_class_balanced_accuracy": test_report["known_class_balanced_accuracy"]},
        "output_dir": str(output_dir),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
