"""Offline ranking metrics: Recall@K, NDCG@K, MRR, catalog coverage, diversity, and cold-start segments.

Every example has exactly one held-out target item. Items the user had
already interacted with are removed from the ranking before scoring.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from pydantic import BaseModel

MASKED_SCORE = -np.inf


class RankingMetrics(BaseModel):
    """Metrics for one model on one set of examples."""

    example_count: int
    recall_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    mean_reciprocal_rank: float
    catalog_coverage_at_k: dict[int, float]
    intra_list_diversity_at_k: dict[int, float]


def mask_seen_items(scores: np.ndarray, seen_item_indices: list[list[int]], target_indices: np.ndarray) -> np.ndarray:
    """Return a copy of the scores with already-seen items (other than the target) set to -inf."""
    masked_scores = scores.astype(np.float64, copy=True)
    for row, seen_indices in enumerate(seen_item_indices):
        indices_to_mask = [index for index in seen_indices if index != target_indices[row]]
        if indices_to_mask:
            masked_scores[row, indices_to_mask] = MASKED_SCORE
    return masked_scores


def target_ranks(scores: np.ndarray, target_indices: np.ndarray) -> np.ndarray:
    """1-based rank of each target; ties are counted pessimistically (the target ranks after equal scores)."""
    target_scores = scores[np.arange(len(target_indices)), target_indices][:, None]
    return (scores > target_scores).sum(axis=1) + (scores == target_scores).sum(axis=1)


def top_k_indices(scores: np.ndarray, cutoff: int) -> np.ndarray:
    """Indices of the K highest scores per row, best first (stable for ties)."""
    return np.argsort(-scores, axis=1, kind="stable")[:, :cutoff]


def recall_at_k(ranks: np.ndarray, cutoff: int) -> float:
    """Share of examples whose target is in the top K."""
    return float((ranks <= cutoff).mean()) if len(ranks) else 0.0


def ndcg_at_k(ranks: np.ndarray, cutoff: int) -> float:
    """NDCG with one relevant item: 1/log2(rank+1) if within K, else 0."""
    if not len(ranks):
        return 0.0
    gains = np.where(ranks <= cutoff, 1.0 / np.log2(ranks + 1.0), 0.0)
    return float(gains.mean())


def mean_reciprocal_rank(ranks: np.ndarray) -> float:
    """Mean of 1/rank over the full catalog ranking."""
    return float((1.0 / ranks).mean()) if len(ranks) else 0.0


def catalog_coverage(recommended_indices: np.ndarray, catalog_size: int) -> float:
    """Share of the catalog that appears in at least one top-K list."""
    return float(len(np.unique(recommended_indices)) / catalog_size) if catalog_size else 0.0


def intra_list_diversity(recommended_indices: np.ndarray, item_genres: list[set[str]]) -> float:
    """Average pairwise genre dissimilarity (1 - Jaccard) inside each top-K list."""
    list_diversities: list[float] = []
    for recommended_row in recommended_indices:
        pair_distances = []
        for first_index, second_index in combinations(recommended_row.tolist(), 2):
            first_genres, second_genres = item_genres[first_index], item_genres[second_index]
            union_size = len(first_genres | second_genres)
            pair_distances.append(1.0 - (len(first_genres & second_genres) / union_size if union_size else 1.0))
        if pair_distances:
            list_diversities.append(float(np.mean(pair_distances)))
    return float(np.mean(list_diversities)) if list_diversities else 0.0


def compute_ranking_metrics(scores: np.ndarray, target_indices: np.ndarray, seen_item_indices: list[list[int]], cutoffs: list[int], item_genres: list[set[str]]) -> RankingMetrics:
    """All ranking metrics for full-catalog scores."""
    masked_scores = mask_seen_items(scores, seen_item_indices, target_indices)
    ranks = target_ranks(masked_scores, target_indices)
    catalog_size = scores.shape[1]
    recommended_by_cutoff = {cutoff: top_k_indices(masked_scores, cutoff) for cutoff in cutoffs}
    return RankingMetrics(
        example_count=len(target_indices),
        recall_at_k={cutoff: round(recall_at_k(ranks, cutoff), 4) for cutoff in cutoffs},
        ndcg_at_k={cutoff: round(ndcg_at_k(ranks, cutoff), 4) for cutoff in cutoffs},
        mean_reciprocal_rank=round(mean_reciprocal_rank(ranks), 4),
        catalog_coverage_at_k={cutoff: round(catalog_coverage(recommended, catalog_size), 4) for cutoff, recommended in recommended_by_cutoff.items()},
        intra_list_diversity_at_k={cutoff: round(intra_list_diversity(recommended, item_genres), 4) for cutoff, recommended in recommended_by_cutoff.items()},
    )
