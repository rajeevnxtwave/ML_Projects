"""Integration tests: train on the sample data with a tiny encoder, then serve recommendations."""

from __future__ import annotations

import pytest
import torch

from catalog_ml.common.config import Settings
from catalog_ml.recommender.data_preparation import HistoryEvent, UserContext
from catalog_ml.recommender.inference import RecommendationRequest
from catalog_ml.recommender.model import CatalogScoringHead
from catalog_ml.recommender.training import compute_batch_loss
from catalog_ml.recommender.workflow import RecommenderWorkflow


def test_scoring_head_scores_whole_catalog_in_one_call() -> None:
    head = CatalogScoringHead(user_vector_size=8, item_count=50)
    scores = head.score_all_items(torch.randn(4, 8))
    assert scores.shape == (4, 50)


def test_scoring_head_rejects_wrong_initial_embedding_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        CatalogScoringHead(user_vector_size=8, item_count=5, initial_item_embeddings=torch.zeros(5, 7))


@pytest.mark.parametrize("loss_name", ["full_softmax", "sampled_softmax"])
def test_both_losses_are_finite_and_differentiable(recommender_test_settings: Settings, loss_name: str) -> None:
    from catalog_ml.recommender.model import GenRecStyleRecommender, UserTextEncoder

    settings = recommender_test_settings.recommender
    settings.loss_name = loss_name
    settings.sampled_negative_count = 5
    encoder = UserTextEncoder(settings.text_encoder_model_name, "mean", 32, trainable=False)
    model = GenRecStyleRecommender(encoder, item_count=20)
    loss = compute_batch_loss(model, torch.randn(3, encoder.hidden_size), torch.tensor([0, 5, 19]), torch.ones(3), settings, torch.Generator().manual_seed(0))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.scoring_head.item_embeddings.weight.grad is not None


def test_train_then_recommend_with_batching_and_cache(recommender_test_settings: Settings) -> None:
    workflow = RecommenderWorkflow(recommender_test_settings)
    training_result = workflow.train()
    assert len(training_result.epoch_history) == recommender_test_settings.recommender.epochs
    assert (recommender_test_settings.recommender.checkpoint_directory / "best.pt").exists()

    service = workflow.load_service()
    history = [HistoryEvent(item_id=1, timestamp=1_600_000_000, rating=5.0), HistoryEvent(item_id=2, timestamp=1_600_100_000, rating=4.0)]
    requests = [
        RecommendationRequest(history=history, context=UserContext(timestamp=1_600_200_000, device="tv"), top_n=5),
        RecommendationRequest(history=[], context=UserContext(timestamp=1_600_200_000), top_n=3),
    ]
    first_responses = service.recommend(requests)
    assert [len(response.items) for response in first_responses] == [5, 3]
    assert not any(response.from_cache for response in first_responses)
    recommended_ids = {item.item_id for item in first_responses[0].items}
    assert recommended_ids.isdisjoint({1, 2}), "already-seen items are excluded"
    scores = [item.score for item in first_responses[0].items]
    assert scores == sorted(scores, reverse=True)

    second_responses = service.recommend(requests[:1])
    assert second_responses[0].from_cache
    assert [item.item_id for item in second_responses[0].items] == [item.item_id for item in first_responses[0].items]
