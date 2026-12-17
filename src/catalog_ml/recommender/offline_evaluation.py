"""Compare the GenRec-style model with the baselines on the time-split test set."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from catalog_ml.common.config import RecommenderSettings
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.evaluation.ranking_metrics import RankingMetrics, compute_ranking_metrics
from catalog_ml.evaluation.reports import write_report_files
from catalog_ml.recommender.baselines import FeatureBasedRanker, ItemCooccurrenceRecommender, PopularityRecommender
from catalog_ml.recommender.data_preparation import CatalogItem, ItemVocabulary, RecommendationExample, TimeSplit
from catalog_ml.recommender.history_text import HistoryToTextConverter
from catalog_ml.recommender.inference import RecommendationService

logger = get_logger(__name__)

SEGMENT_ALL = "all"
SEGMENT_NEW_USERS = "new_users"
SEGMENT_NEW_ITEMS = "new_items"


class ModelComparisonReport(BaseModel):
    """Metrics per model and per segment."""

    dataset_description: str
    test_example_count: int
    segment_sizes: dict[str, int]
    metrics: dict[str, dict[str, RankingMetrics]]


def segment_example_positions(examples: list[RecommendationExample], items_seen_in_training: set[int], cold_start_user_max_history: int) -> dict[str, list[int]]:
    """Positions of the examples in each segment: all, new users (short history), new items (target unseen in training)."""
    return {
        SEGMENT_ALL: list(range(len(examples))),
        SEGMENT_NEW_USERS: [position for position, example in enumerate(examples) if len(example.history) <= cold_start_user_max_history],
        SEGMENT_NEW_ITEMS: [position for position, example in enumerate(examples) if example.target_item_id not in items_seen_in_training],
    }


def score_with_genrec(service: RecommendationService, examples: list[RecommendationExample], converter: HistoryToTextConverter) -> np.ndarray:
    """Full-catalog scores from the trained GenRec-style model."""
    user_texts = [converter.build_user_history_text(example.history, example.context) for example in examples]
    return service.score_user_texts(user_texts).numpy()


def compare_models(
    split: TimeSplit,
    training_interactions: pd.DataFrame,
    catalog: dict[int, CatalogItem],
    converter: HistoryToTextConverter,
    service: RecommendationService,
    settings: RecommenderSettings,
    random_seed: int,
    dataset_description: str,
) -> ModelComparisonReport:
    """Score every model on the test examples and compute metrics per segment."""
    vocabulary = ItemVocabulary(list(catalog))
    test_examples = split.test_examples
    target_indices = np.array([vocabulary.index_of(example.target_item_id) for example in test_examples])
    seen_item_indices = [[vocabulary.index_of(event.item_id) for event in example.history] for example in test_examples]
    item_genres = [set(catalog[item_id].genres) for item_id in vocabulary.item_ids]

    popularity = PopularityRecommender(training_interactions, vocabulary, settings.positive_rating_threshold)
    cooccurrence = ItemCooccurrenceRecommender(training_interactions, vocabulary, settings.positive_rating_threshold)
    feature_ranker = FeatureBasedRanker(popularity, cooccurrence, catalog, vocabulary, settings.positive_rating_threshold, settings.baseline_candidate_count, random_seed)
    logger.info("Training the LightGBM baseline on %d examples", len(split.train_examples))
    feature_ranker.fit(split.train_examples)

    logger.info("Scoring %d test examples with every model", len(test_examples))
    scores_by_model = {
        "popularity": popularity.score_examples(test_examples),
        "item_cooccurrence": cooccurrence.score_examples(test_examples),
        "lightgbm_features": feature_ranker.score_examples(test_examples),
        "genrec_style": score_with_genrec(service, test_examples, converter),
    }
    segments = segment_example_positions(test_examples, split.items_seen_in_training, settings.cold_start_user_max_history)
    metrics: dict[str, dict[str, RankingMetrics]] = {}
    for model_name, scores in scores_by_model.items():
        metrics[model_name] = {}
        for segment_name, positions in segments.items():
            if not positions:
                continue
            metrics[model_name][segment_name] = compute_ranking_metrics(
                scores[positions], target_indices[positions], [seen_item_indices[position] for position in positions], settings.evaluation_cutoffs, item_genres
            )
    return ModelComparisonReport(
        dataset_description=dataset_description,
        test_example_count=len(test_examples),
        segment_sizes={segment_name: len(positions) for segment_name, positions in segments.items()},
        metrics=metrics,
    )


def render_comparison_markdown(report: ModelComparisonReport, cutoffs: list[int]) -> str:
    """Markdown tables: one per segment, one row per model."""
    lines = [f"# Recommender comparison: {report.dataset_description}", "", f"Test examples: {report.test_example_count}.", ""]
    for segment_name, segment_size in report.segment_sizes.items():
        lines += [f"## Segment: {segment_name} ({segment_size} examples)", ""]
        if segment_size == 0:
            lines += ["No test examples fall in this segment.", ""]
            continue
        header = ["Model", *[f"Recall@{k}" for k in cutoffs], *[f"NDCG@{k}" for k in cutoffs], "MRR", *[f"Coverage@{k}" for k in cutoffs], *[f"Diversity@{k}" for k in cutoffs]]
        lines += ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
        for model_name, metrics_by_segment in report.metrics.items():
            if segment_name not in metrics_by_segment:
                continue
            segment_metrics = metrics_by_segment[segment_name]
            row = [
                model_name,
                *[f"{segment_metrics.recall_at_k[k]:.4f}" for k in cutoffs],
                *[f"{segment_metrics.ndcg_at_k[k]:.4f}" for k in cutoffs],
                f"{segment_metrics.mean_reciprocal_rank:.4f}",
                *[f"{segment_metrics.catalog_coverage_at_k[k]:.4f}" for k in cutoffs],
                *[f"{segment_metrics.intra_list_diversity_at_k[k]:.4f}" for k in cutoffs],
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def write_comparison_report(report: ModelComparisonReport, cutoffs: list[int], output_directory: Path) -> tuple[Path, Path]:
    """Write the comparison as JSON and Markdown."""
    return write_report_files(report, render_comparison_markdown(report, cutoffs), output_directory, "model_comparison")
