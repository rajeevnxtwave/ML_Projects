"""End-to-end Part 2 workflow used by the CLI and the API: prepare data, train, evaluate, serve."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from catalog_ml.common.config import Settings
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.recommender.data_preparation import CatalogItem, TimeSplit, build_time_split, load_catalog, load_interactions
from catalog_ml.recommender.history_text import HistoryToTextConverter, load_history_text_template
from catalog_ml.recommender.inference import RecommendationService
from catalog_ml.recommender.offline_evaluation import ModelComparisonReport, compare_models, write_comparison_report
from catalog_ml.recommender.training import TrainingResult, train_recommender

logger = get_logger(__name__)


class RecommenderWorkflow:
    """Loads the data once and runs training, evaluation and inference."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.recommender_settings = settings.recommender
        self.catalog: dict[int, CatalogItem] = load_catalog(self.recommender_settings.movies_path)
        self.converter = HistoryToTextConverter(
            template=load_history_text_template(self.recommender_settings.template_path),
            catalog=self.catalog,
            positive_rating_threshold=self.recommender_settings.positive_rating_threshold,
            recent_items_in_full=self.recommender_settings.recent_items_in_full,
            older_history_top_genres=self.recommender_settings.older_history_top_genres,
        )
        self._interactions: pd.DataFrame | None = None
        self._split: TimeSplit | None = None

    @property
    def interactions(self) -> pd.DataFrame:
        """All interactions, sorted by time (loaded on first use)."""
        if self._interactions is None:
            self._interactions = load_interactions(self.recommender_settings.ratings_path)
        return self._interactions

    @property
    def split(self) -> TimeSplit:
        """The time-based train/validation/test split (built on first use)."""
        if self._split is None:
            self._split = build_time_split(
                self.interactions,
                self.recommender_settings.validation_fraction,
                self.recommender_settings.test_fraction,
                self.recommender_settings.positive_rating_threshold,
                self.recommender_settings.minimum_history_length,
                self.recommender_settings.max_examples_per_user,
            )
            logger.info(
                "Time split: %d train, %d validation, %d test examples",
                len(self._split.train_examples),
                len(self._split.validation_examples),
                len(self._split.test_examples),
            )
        return self._split

    def train(self) -> TrainingResult:
        """Train the GenRec-style model and return where the best checkpoint is."""
        return train_recommender(self.split, self.catalog, self.converter, self.recommender_settings, self.settings.random_seed)

    def load_service(self, checkpoint_path: Path | None = None) -> RecommendationService:
        """Load the inference service from a checkpoint (the best one by default)."""
        resolved_path = checkpoint_path or self.recommender_settings.checkpoint_directory / "best.pt"
        return RecommendationService.from_checkpoint(resolved_path, self.catalog, self.converter, self.recommender_settings)

    def evaluate(self, checkpoint_path: Path | None = None) -> ModelComparisonReport:
        """Compare the trained model with the baselines on the test split and write the report."""
        training_interactions = self.interactions[self.interactions["timestamp"] < self.split.validation_start_timestamp]
        report = compare_models(
            split=self.split,
            training_interactions=training_interactions,
            catalog=self.catalog,
            converter=self.converter,
            service=self.load_service(checkpoint_path),
            settings=self.recommender_settings,
            random_seed=self.settings.random_seed,
            dataset_description=str(self.recommender_settings.ratings_path),
        )
        output_directory = self.settings.artifacts_directory / "reports" / "recommender"
        write_comparison_report(report, self.recommender_settings.evaluation_cutoffs, output_directory)
        return report
