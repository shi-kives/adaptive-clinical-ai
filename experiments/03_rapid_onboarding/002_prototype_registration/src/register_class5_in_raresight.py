"""Register the frozen validation-selected class-5 support set in RareSight.

This command is intentionally explicit and refuses to overwrite an existing
class-5 directory or a non-empty Chroma store. It updates the support manifest,
rebuilds the reference index with the same checkpoint used for evaluation, and
then calls the shared Experiment 3/b Chroma registration function.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import chromadb
import numpy as np
import torch
from PIL import Image


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive-root", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--rare-sight-root", type=Path, default=Path(r"C:\Users\shriya\rare-sight"))
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "class_5_run2")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\shriya\rare-sight\results\models\best_model_efficientnet_b3_run2.pt"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-threads", type=int, default=min(8, torch.get_num_threads()))
    args = parser.parse_args()

    adaptive_root = args.adaptive_root.resolve()
    rare_sight_root = args.rare_sight_root.resolve()
    run_dir = args.run_dir.resolve()
    checkpoint_path = args.checkpoint.resolve()
    support_root = rare_sight_root / "data" / "support"
    support_dir = support_root / "class_5"
    manifest_path = rare_sight_root / "data" / "support_manifest.json"
    chroma_path = rare_sight_root / "chroma_store"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if support_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing support images: {support_dir}")
    if chroma_path.exists() and any(chroma_path.iterdir()):
        raise FileExistsError(f"Refusing to replace non-empty Chroma store: {chroma_path}")

    selected = json.loads((run_dir / "selected_strategy.json").read_text(encoding="utf-8"))
    run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "selected_strategy_test_metrics.json").read_text(encoding="utf-8"))
    strategy = selected["selected_strategy"]
    budget = int(selected["support_budget"])
    if strategy not in {"random", "herding", "kmeans", "kcenter", "diversity_representation"}:
        raise ValueError(f"Unknown selected strategy: {strategy}")
    chosen = json.loads((run_dir / "strategy_selections.json").read_text(encoding="utf-8"))[strategy][str(budget)]
    if chosen["sample_ids"] != selected["selected_sample_ids"]:
        raise ValueError("Selected sample IDs do not match the saved strategy results")

    candidate_rows = read_csv(run_dir / "train_manifest_label_free.csv")
    candidate_by_id = {row["sample_id"]: row for row in candidate_rows}
    if len(candidate_rows) != 50 or any(sample_id not in candidate_by_id for sample_id in chosen["sample_ids"]):
        raise ValueError("Chosen support IDs must be drawn from the saved 50-image candidate manifest")
    train_cache_dir = adaptive_root / "experiments" / "01_annotation" / "results" / "manifest_image_cache" / "classes_9" / "train"
    train_indices = np.load(train_cache_dir / "sample_indices.npy", mmap_mode="r")
    cache_meta = json.loads((train_cache_dir / "metadata.json").read_text(encoding="utf-8"))
    cache = np.memmap(train_cache_dir / "images.dat", mode="r", dtype=np.dtype(cache_meta["dtype"]),
                      shape=(len(train_indices), *cache_meta["row_shape"]))
    cache_position = {int(index): row for row, index in enumerate(train_indices)}
    npz = np.load(run_dir / "embedding_cache.npz", allow_pickle=False)
    candidate_ids = npz["candidate_sample_ids"].astype(str).tolist()
    candidate_embeddings = np.asarray(npz["candidate_embeddings"], dtype=np.float32)
    if candidate_ids != [row["sample_id"] for row in candidate_rows]:
        raise ValueError("Candidate embedding IDs and candidate manifest are out of sync")
    positions_by_id = {sample_id: index for index, sample_id in enumerate(candidate_ids)}
    expected = candidate_embeddings[np.asarray([positions_by_id[sample_id] for sample_id in chosen["sample_ids"]])]
    saved_ids = np.asarray(chosen["sample_ids"], dtype=str)
    selected_positions = [positions_by_id[sample_id] for sample_id in saved_ids.tolist()]

    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "5" in original_manifest["classes"]:
        raise ValueError("Class 5 already exists in the RareSight support manifest")
    support_dir.mkdir(parents=True, exist_ok=False)
    support_records = []
    image_paths = {}
    try:
        for sample_id in chosen["sample_ids"]:
            row = candidate_by_id[sample_id]
            source_index = int(row["sample_index"])
            if source_index not in cache_position:
                raise ValueError(f"Candidate image {sample_id} is missing from the image cache")
            image = np.asarray(cache[cache_position[source_index]])
            filename = f"img_{source_index}.png"
            destination = support_dir / filename
            Image.fromarray(image).save(destination, format="PNG")
            support_records.append({
                "file_name": filename,
                "source_split": "train",
                "source_index": source_index,
                "sample_id": sample_id,
            })
            image_paths[sample_id] = str(destination.resolve())

        updated_manifest = dict(original_manifest)
        updated_manifest["classes"] = dict(original_manifest["classes"])
        updated_manifest["classes"]["5"] = support_records
        counts = {str(class_id): len(records) for class_id, records in updated_manifest["classes"].items()}
        updated_manifest["class_sample_counts"] = counts
        updated_manifest["registration"] = {
            "class_id": 5,
            "selection_strategy": strategy,
            "support_budget": budget,
            "candidate_pool_size": len(candidate_rows),
            "selected_sample_ids": chosen["sample_ids"],
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "selection_criterion": selected["selection_criterion"],
        }
        temporary_manifest = manifest_path.with_suffix(".json.tmp")
        temporary_manifest.write_text(json.dumps(updated_manifest, indent=2), encoding="utf-8")
        temporary_manifest.replace(manifest_path)

        sys.path.insert(0, str(rare_sight_root))
        registration_src = adaptive_root / "experiments" / "03_rapid_onboarding" / "002_prototype_registration" / "src"
        sys.path.insert(0, str(registration_src))
        from src.models.embedding_generator import EmbeddingGenerator
        from src.retrieval.index_builder import build_support_index
        from prototype_registration import get_or_create_collections, register_selected_support_set

        torch.set_num_threads(args.num_threads)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint.get("config", {})
        model = EmbeddingGenerator(config.get("backbone", "efficientnet_b3"),
                                   embed_dim=int(config.get("embed_dim", 128)), pretrained=False)
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
        if state and all(str(key).startswith("module.") for key in state):
            state = {str(key).removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
        model = model.eval()

        # Re-embed all reference classes with the same checkpoint, so the new
        # class prototype is compared in the exact same feature space.
        chroma_path.mkdir(parents=True, exist_ok=True)
        prototypes, supports = build_support_index(
            model=model,
            support_root=str(support_root),
            class_names=list(range(9)),
            modality="path",
            chroma_path=str(chroma_path),
            dataset_tag="PathMNIST",
            device=torch.device("cpu"),
        )
        client = chromadb.PersistentClient(path=str(chroma_path))
        prototypes, supports = get_or_create_collections(client)
        registration = register_selected_support_set(
            candidate_embeddings=candidate_embeddings,
            candidate_sample_ids=candidate_ids,
            selection_result=chosen,
            strategy_name=strategy,
            budget=budget,
            class_name="class_5",
            dataset_tag="PathMNIST",
            prototype_collection=prototypes,
            support_collection=supports,
            image_paths=image_paths,
        )
        if not np.allclose(registration["prototype_embedding"], expected.mean(axis=0), rtol=0, atol=1e-6):
            raise AssertionError("Registered prototype differs from the frozen candidate embeddings")
        stored = prototypes.get(ids=[registration["prototype_id"]], include=["embeddings", "metadatas", "documents"])
        if len(stored["ids"]) != 1 or prototypes.count() != 9 or supports.count() != 80 + budget:
            raise AssertionError("Unexpected Chroma prototype/support counts after registration")
        query = prototypes.query(query_embeddings=[registration["prototype_embedding"]], n_results=1)
        if query["ids"][0][0] != registration["prototype_id"]:
            raise AssertionError("Registered prototype is not retrievable from the prototype collection")

        report = {
            "registration": registration,
            "selection_validation_metrics": selected["validation_metrics"],
            "selected_strategy_test_metrics": metrics["test_metrics"],
            "chroma_path": str(chroma_path),
            "prototype_count": prototypes.count(),
            "support_image_count": supports.count(),
            "stored_metadata": stored["metadatas"][0],
            "registered_class_display_name": "Smooth Muscle",
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
        }
        (run_dir / "prototype_registration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    except Exception:
        # The new class support directory is safe to remove only if it is still
        # the exact class-5 child created under RareSight's support root.
        resolved_support_root = support_root.resolve()
        resolved_support_dir = support_dir.resolve()
        if resolved_support_dir.parent == resolved_support_root and resolved_support_dir.name == "class_5":
            for child in resolved_support_dir.iterdir():
                child.unlink()
            resolved_support_dir.rmdir()
        # Restore the original manifest on failure before a successful report.
        manifest_path.write_text(json.dumps(original_manifest, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
