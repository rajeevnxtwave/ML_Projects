"""Unit tests for the time-based split and the ranking metrics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from catalog_ml.common.data_loading import DataFileError
from catalog_ml.evaluation.ranking_metrics import (
    catalog_coverage,
    compute_ranking_metrics,
    intra_list_diversity,
    mask_seen_items,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    target_ranks,
)
from catalog_ml.recommender.data_preparation import build_time_split, load_catalog, load_interactions, parse_release_year

SAMPLE_DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "sample" / "movielens"


def test_release_year_parsing() -> None:
    assert parse_release_year("Heat (1995)") == 1995
    assert parse_release_year("No Year") is None


def test_time_split_never_leaks_future_events() -> None:
    interactions = load_interactions(SAMPLE_DIRECTORY / "ratings.csv")
    split = build_time_split(interactions, 0.1, 0.1, positive_rating_threshold=4.0, minimum_history_length=1, max_examples_per_user=50)
    assert split.train_examples and split.validation_examples and split.test_examples
    assert all(example.context.timestamp < split.validation_start_timestamp for example in split.train_examples)
    assert all(split.validation_start_timestamp <= example.context.timestamp < split.test_start_timestamp for example in split.validation_examples)
    assert all(example.context.timestamp >= split.test_start_timestamp for example in split.test_examples)
    for example in split.train_examples + split.validation_examples + split.test_examples:
        assert all(event.timestamp < example.context.timestamp for event in example.history)
        assert example.target_rating >= 4.0
    training_items = set(interactions[interactions["timestamp"] < split.validation_start_timestamp]["movieId"])
    assert split.items_seen_in_training == training_items


def test_max_examples_per_user_keeps_the_most_recent() -> None:
    interactions = load_interactions(SAMPLE_DIRECTORY / "ratings.csv")
    split = build_time_split(interactions, 0.1, 0.1, positive_rating_threshold=4.0, minimum_history_length=1, max_examples_per_user=1)
    user_ids = [example.user_id for example in split.train_examples]
    assert len(user_ids) == len(set(user_ids))


def test_loaders_report_missing_columns(tmp_path: Path) -> None:
    bad_ratings = tmp_path / "ratings.csv"
    pd.DataFrame({"userId": [1], "movieId": [1]}).to_csv(bad_ratings, index=False)
    with pytest.raises(DataFileError, match="missing columns"):
        load_interactions(bad_ratings)
    with pytest.raises(DataFileError, match="not found"):
        load_catalog(tmp_path / "missing.csv")


def test_rank_metrics_on_known_ranks() -> None:
    ranks = np.array([1, 2, 5, 20])
    assert recall_at_k(ranks, 2) == pytest.approx(0.5)
    assert ndcg_at_k(ranks, 5) == pytest.approx((1.0 + 1 / math.log2(3) + 1 / math.log2(6)) / 4)
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 0.5 + 0.2 + 0.05) / 4)


def test_ties_are_ranked_pessimistically() -> None:
    scores = np.array([[1.0, 1.0, 1.0, 0.0]])
    assert target_ranks(scores, np.array([0]))[0] == 3


def test_seen_items_are_masked_but_target_is_kept() -> None:
    scores = np.array([[5.0, 4.0, 3.0]])
    masked = mask_seen_items(scores, [[0, 2]], np.array([2]))
    assert masked[0, 0] == -np.inf and masked[0, 2] == 3.0
    assert target_ranks(masked, np.array([2]))[0] == 2


def test_coverage_and_diversity() -> None:
    recommended = np.array([[0, 1], [0, 2]])
    assert catalog_coverage(recommended, catalog_size=4) == pytest.approx(0.75)
    genres = [{"A"}, {"A"}, {"B"}, {"C"}]
    assert intra_list_diversity(recommended, genres) == pytest.approx(0.5)


def test_compute_ranking_metrics_end_to_end() -> None:
    scores = np.array([[0.9, 0.1, 0.5], [0.2, 0.8, 0.1]])
    metrics = compute_ranking_metrics(scores, np.array([2, 1]), [[0], []], cutoffs=[1, 2], item_genres=[{"A"}, {"B"}, {"A", "B"}])
    assert metrics.recall_at_k == {1: 1.0, 2: 1.0}
    assert metrics.mean_reciprocal_rank == 1.0
