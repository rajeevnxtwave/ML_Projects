"""Smoke test: train, evaluate against every baseline, and write the comparison report on sample data."""

from __future__ import annotations

import pytest

from catalog_ml.common.config import Settings
from catalog_ml.recommender.workflow import RecommenderWorkflow


@pytest.mark.smoke
def test_train_and_compare_with_baselines(recommender_test_settings: Settings) -> None:
    workflow = RecommenderWorkflow(recommender_test_settings)
    workflow.train()
    report = workflow.evaluate()
    assert set(report.metrics) == {"popularity", "item_cooccurrence", "lightgbm_features", "genrec_style"}
    for metrics_by_segment in report.metrics.values():
        all_examples = metrics_by_segment["all"]
        assert all_examples.example_count == report.test_example_count
        assert 0.0 <= all_examples.mean_reciprocal_rank <= 1.0
    report_directory = recommender_test_settings.artifacts_directory / "reports" / "recommender"
    assert (report_directory / "model_comparison.md").exists()
    assert (report_directory / "model_comparison.json").exists()
