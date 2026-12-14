"""Register one newly onboarded class in RareSight-compatible Chroma stores.

The caller passes the output of the *one selected* Experiment 3/a strategy.
This module never receives labels or query/evaluation examples. It averages the
selected support embeddings and stores that vector as the class prototype.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


PROTOTYPE_COLLECTION = "prototypes"
SUPPORT_COLLECTION = "support_images"


def get_or_create_collections(client):
    """Get RareSight-named collections, using squared-L2 Chroma distance."""
    metadata = {"hnsw:space": "l2"}
    prototypes = client.get_or_create_collection(
        name=PROTOTYPE_COLLECTION, metadata=metadata
    )
    supports = client.get_or_create_collection(
        name=SUPPORT_COLLECTION, metadata=metadata
    )
    return prototypes, supports


def _validated_candidates(embeddings, sample_ids):
    values = np.asarray(embeddings, dtype=np.float32)
    ids = [str(value) for value in sample_ids]
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("candidate_embeddings must be a non-empty 2D array")
    if len(ids) != len(values) or len(set(ids)) != len(ids):
        raise ValueError("sample_ids must be unique and match candidate rows")
    if not np.isfinite(values).all():
        raise ValueError("candidate_embeddings contain non-finite values")
    return values, ids


def _read_selection(selection_result, budget):
    """Read a single selector result: {row_positions, sample_ids}."""
    key = str(int(budget))
    if key in selection_result and isinstance(selection_result[key], Mapping):
        selected = selection_result[key]
    else:
        selected = selection_result
    if "row_positions" not in selected or "sample_ids" not in selected:
        raise ValueError("selection_result must contain row_positions and sample_ids")
    positions = [int(position) for position in selected["row_positions"]]
    ids = [str(value) for value in selected["sample_ids"]]
    if not positions or len(positions) != len(ids):
        raise ValueError("selection positions and IDs must be non-empty and aligned")
    if len(set(positions)) != len(positions) or len(set(ids)) != len(ids):
        raise ValueError("selection contains duplicate positions or IDs")
    return positions, ids


def _existing_ids(collection, where):
    result = collection.get(where=where, include=[])
    return list(result.get("ids", []))


def register_selected_support_set(
    *,
    candidate_embeddings,
    candidate_sample_ids: Sequence[str],
    selection_result: Mapping,
    strategy_name: str,
    budget: int,
    class_name: str,
    dataset_tag: str,
    prototype_collection,
    support_collection,
    image_paths: Mapping[str, str] | None = None,
):
    """Upsert the prototype and selected examples for one new class.

    ``selection_result`` is the output for a single method from Experiment 3/a,
    either its ``{budget: result}`` mapping or one ``result`` object. Existing
    records for this dataset/class are replaced so re-registration with a new
    selector or support budget cannot leave stale supports behind.
    """
    values, candidate_ids = _validated_candidates(
        candidate_embeddings, candidate_sample_ids
    )
    positions, selected_ids = _read_selection(selection_result, budget)
    if any(position < 0 or position >= len(values) for position in positions):
        raise IndexError("selection row position is outside candidate pool")
    expected_ids = [candidate_ids[position] for position in positions]
    if selected_ids != expected_ids:
        raise ValueError("selection sample IDs do not match their candidate row positions")
    if not strategy_name or not class_name or not dataset_tag:
        raise ValueError("strategy_name, class_name, and dataset_tag are required")

    chosen = values[np.asarray(positions, dtype=np.int64)]
    prototype = chosen.mean(axis=0, dtype=np.float64).astype(np.float32)
    prototype_id = f"proto_{dataset_tag}_{class_name}"
    support_ids = [f"support_{dataset_tag}_{class_name}_{i}" for i in range(len(positions))]
    common_filter = {"$and": [{"dataset": dataset_tag}, {"class": class_name}]}

    # Write support records and prototype before pruning old support IDs. Thus
    # validation or write errors never delete the currently registered class.
    support_metadata = [
        {
            "class": class_name,
            "dataset": dataset_tag,
            "support_index": int(index),
            "sample_id": sample_id,
            "selection_strategy": strategy_name,
            "support_budget": int(budget),
            **({"image_path": str(image_paths[sample_id])} if image_paths and sample_id in image_paths else {}),
        }
        for index, sample_id in enumerate(selected_ids)
    ]
    support_collection.upsert(
        ids=support_ids,
        embeddings=chosen.tolist(),
        documents=[class_name] * len(support_ids),
        metadatas=support_metadata,
    )
    prototype_collection.upsert(
        ids=[prototype_id],
        embeddings=[prototype.tolist()],
        documents=[class_name],
        metadatas=[
            {
                "class": class_name,
                "dataset": dataset_tag,
                "n_support": int(len(selected_ids)),
                "selection_strategy": strategy_name,
                "support_budget": int(budget),
                "support_sample_ids": ",".join(selected_ids),
            }
        ],
    )

    old_ids = _existing_ids(support_collection, common_filter)
    stale_ids = [record_id for record_id in old_ids if record_id not in set(support_ids)]
    if stale_ids:
        support_collection.delete(ids=stale_ids)

    return {
        "class_name": class_name,
        "dataset_tag": dataset_tag,
        "strategy_name": strategy_name,
        "support_budget": int(budget),
        "selected_sample_ids": selected_ids,
        "prototype_id": prototype_id,
        "prototype_embedding": prototype.tolist(),
        "support_record_ids": support_ids,
        "stale_support_records_removed": len(stale_ids),
    }


def remove_registered_class(*, class_name: str, dataset_tag: str, prototype_collection, support_collection):
    """Remove only this class/dataset's prototype and selected support records."""
    where = {"$and": [{"dataset": dataset_tag}, {"class": class_name}]}
    prototype_ids = _existing_ids(prototype_collection, where)
    support_ids = _existing_ids(support_collection, where)
    if prototype_ids:
        prototype_collection.delete(ids=prototype_ids)
    if support_ids:
        support_collection.delete(ids=support_ids)
    return {"prototype_records_removed": len(prototype_ids), "support_records_removed": len(support_ids)}
