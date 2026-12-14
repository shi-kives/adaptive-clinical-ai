"""Deterministic support-set selection methods for frozen embeddings.

All selectors receive embeddings and optional sample IDs only. Labels and
held-out query data are deliberately outside this module's interface.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from sklearn.cluster import KMeans


DEFAULT_BUDGETS = (1, 3, 5, 10, 15, 20, 30, 40, 50)
STRATEGIES = (
    "random",
    "herding",
    "kmeans",
    "kcenter",
    "diversity_representation",
)


def _validate_embeddings(embeddings, sample_ids=None):
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("embeddings must be a non-empty 2D array")
    if not np.isfinite(values).all():
        raise ValueError("embeddings contain non-finite values")
    if sample_ids is None:
        ids = np.arange(len(values)).astype(str)
    else:
        ids = np.asarray([str(value) for value in sample_ids], dtype=object)
        if ids.ndim != 1 or len(ids) != len(values):
            raise ValueError("sample_ids must have one ID per embedding")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError("sample_ids must be unique")
    return values, ids


def _smallest_id(indices, sample_ids):
    return min((int(index) for index in indices), key=lambda index: str(sample_ids[index]))


def random_ranking(n_samples: int, seed: int = 42) -> np.ndarray:
    if n_samples < 0:
        raise ValueError("n_samples cannot be negative")
    return np.random.default_rng(seed).permutation(n_samples).astype(np.int64)


def herding_ranking(embeddings, sample_ids=None) -> np.ndarray:
    """Greedily approximate the candidate-pool mean with the selected mean."""
    values, ids = _validate_embeddings(embeddings, sample_ids)
    target_mean = values.mean(axis=0)
    running_sum = np.zeros(values.shape[1], dtype=np.float64)
    available = np.ones(len(values), dtype=bool)
    ranking = []

    for selected_count in range(len(values)):
        candidates = np.flatnonzero(available)
        # Minimize the distance from the mean of selected + candidate to the
        # full-pool mean. The common denominator does not affect the argmin.
        residuals = (selected_count + 1) * target_mean - (running_sum + values[candidates])
        errors = np.einsum("ij,ij->i", residuals, residuals)
        best_error = errors.min()
        tied = candidates[np.isclose(errors, best_error, rtol=0.0, atol=1e-12)]
        chosen = _smallest_id(tied, ids)
        ranking.append(chosen)
        running_sum += values[chosen]
        available[chosen] = False

    return np.asarray(ranking, dtype=np.int64)


def _centroid_seed(values, ids):
    distances = np.linalg.norm(values - values.mean(axis=0), axis=1)
    nearest = np.flatnonzero(np.isclose(distances, distances.min(), rtol=0.0, atol=1e-12))
    return _smallest_id(nearest, ids)


def kcenter_ranking(embeddings, sample_ids=None) -> np.ndarray:
    """Farthest-first traversal minimizing the maximum nearest-support distance."""
    values, ids = _validate_embeddings(embeddings, sample_ids)
    first = _centroid_seed(values, ids)
    ranking = [first]
    min_distance = np.linalg.norm(values - values[first], axis=1)
    min_distance[first] = -np.inf

    while len(ranking) < len(values):
        maximum = min_distance.max()
        tied = np.flatnonzero(np.isclose(min_distance, maximum, rtol=0.0, atol=1e-12))
        chosen = _smallest_id(tied, ids)
        ranking.append(chosen)
        min_distance = np.minimum(min_distance, np.linalg.norm(values - values[chosen], axis=1))
        min_distance[ranking] = -np.inf
    return np.asarray(ranking, dtype=np.int64)


def diversity_representation_ranking(embeddings, sample_ids=None) -> np.ndarray:
    """Greedy max-sum diversity: add the point farthest on average from the set.

    This is deliberately distinct from K-center. K-center maximizes distance to
    the nearest selected item; this method maximizes average distance to all
    selected items at each step.
    """
    values, ids = _validate_embeddings(embeddings, sample_ids)
    first = _centroid_seed(values, ids)
    ranking = [first]
    available = np.ones(len(values), dtype=bool)
    available[first] = False
    distance_sum = np.linalg.norm(values - values[first], axis=1)

    while available.any():
        candidates = np.flatnonzero(available)
        mean_distances = distance_sum[candidates] / len(ranking)
        maximum = mean_distances.max()
        tied = candidates[np.isclose(mean_distances, maximum, rtol=0.0, atol=1e-12)]
        chosen = _smallest_id(tied, ids)
        ranking.append(chosen)
        available[chosen] = False
        distance_sum += np.linalg.norm(values - values[chosen], axis=1)

    return np.asarray(ranking, dtype=np.int64)


def kmeans_selection(embeddings, k: int, sample_ids=None, seed: int = 42, n_init: int = 10) -> np.ndarray:
    """Return one real candidate nearest each of K-means' K cluster centers."""
    values, ids = _validate_embeddings(embeddings, sample_ids)
    if not 1 <= int(k) <= len(values):
        raise ValueError(f"k must be between 1 and candidate count ({len(values)})")
    model = KMeans(n_clusters=int(k), random_state=int(seed), n_init=int(n_init))
    cluster_labels = model.fit_predict(values)
    representatives = []

    for cluster_id, center in enumerate(model.cluster_centers_):
        members = np.flatnonzero(cluster_labels == cluster_id)
        if len(members) == 0:
            # Duplicate embeddings can leave a requested cluster empty. Pick
            # the closest not-yet-used candidate so the requested support set
            # still contains K distinct examples.
            members = np.asarray(
                [index for index in range(len(values)) if index not in representatives],
                dtype=np.int64,
            )
        distances = np.linalg.norm(values[members] - center, axis=1)
        best = members[np.isclose(distances, distances.min(), rtol=0.0, atol=1e-12)]
        representatives.append(_smallest_id(best, ids))

    return np.asarray(representatives, dtype=np.int64)


def select_support_sets(
    embeddings,
    sample_ids: Sequence[str],
    budgets: Iterable[int] = DEFAULT_BUDGETS,
    seed: int = 42,
    kmeans_n_init: int = 10,
):
    """Select support IDs and row positions for each method and budget.

    Prefix methods share a complete ranking, making their budget selections
    nested. K-means is independently fit at each requested budget and is
    deterministic, but its selections are not guaranteed to be nested.
    """
    values, ids = _validate_embeddings(embeddings, sample_ids)
    budgets = tuple(int(k) for k in budgets)
    if not budgets or any(k < 1 for k in budgets):
        raise ValueError("budgets must contain positive integers")
    if len(set(budgets)) != len(budgets):
        raise ValueError("budgets must be unique")
    if max(budgets) > len(values):
        raise ValueError(f"largest budget ({max(budgets)}) exceeds pool size ({len(values)})")

    rankings = {
        "random": random_ranking(len(values), seed),
        "herding": herding_ranking(values, ids),
        "kcenter": kcenter_ranking(values, ids),
        "diversity_representation": diversity_representation_ranking(values, ids),
    }
    output = {strategy: {} for strategy in STRATEGIES}
    for strategy, ranking in rankings.items():
        for budget in budgets:
            selected = ranking[:budget]
            output[strategy][str(budget)] = {
                "row_positions": selected.astype(int).tolist(),
                "sample_ids": ids[selected].tolist(),
            }

    for budget in budgets:
        selected = kmeans_selection(values, budget, ids, seed=seed, n_init=kmeans_n_init)
        output["kmeans"][str(budget)] = {
            "row_positions": selected.astype(int).tolist(),
            "sample_ids": ids[selected].tolist(),
        }
    return output
