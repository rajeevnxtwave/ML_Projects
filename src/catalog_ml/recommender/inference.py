"""Fast inference for the GenRec-style recommender: batching, caching and full-catalog scoring."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path

import torch
from pydantic import BaseModel, Field

from catalog_ml.common.config import RecommenderSettings
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.recommender.data_preparation import CatalogItem, HistoryEvent, ItemVocabulary, UserContext
from catalog_ml.recommender.history_text import HistoryToTextConverter
from catalog_ml.recommender.model import GenRecStyleRecommender, UserTextEncoder

logger = get_logger(__name__)

MAXIMUM_HISTORY_EVENTS = 5000
MAXIMUM_TOP_N = 100


class RecommendationRequest(BaseModel):
    """One user's history and context."""

    history: list[HistoryEvent] = Field(default_factory=list, max_length=MAXIMUM_HISTORY_EVENTS)
    context: UserContext
    top_n: int | None = Field(default=None, gt=0, le=MAXIMUM_TOP_N)
    exclude_seen_items: bool = True


class RecommendedItem(BaseModel):
    """One recommended item with its score."""

    item_id: int
    title: str
    genres: list[str]
    score: float


class RecommendationResponse(BaseModel):
    """Top-N items for one request."""

    items: list[RecommendedItem]
    user_text: str
    from_cache: bool


class LeastRecentlyUsedCache:
    """A small thread-safe LRU cache from text hash to pooled user vector."""

    def __init__(self, maximum_size: int) -> None:
        self.maximum_size = maximum_size
        self._entries: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> torch.Tensor | None:
        """Return a cached vector and mark it as recently used."""
        with self._lock:
            if key not in self._entries:
                return None
            self._entries.move_to_end(key)
            return self._entries[key]

    def put(self, key: str, value: torch.Tensor) -> None:
        """Store a vector, evicting the least recently used one if full."""
        if self.maximum_size == 0:
            return
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self.maximum_size:
                self._entries.popitem(last=False)


def hash_text(text: str) -> str:
    """Stable cache key for a user text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RecommendationService:
    """Loads a trained checkpoint and serves top-N recommendations."""

    def __init__(self, model: GenRecStyleRecommender, vocabulary: ItemVocabulary, catalog: dict[int, CatalogItem], converter: HistoryToTextConverter, settings: RecommenderSettings) -> None:
        self.model = model.eval()
        self.vocabulary = vocabulary
        self.catalog = catalog
        self.converter = converter
        self.settings = settings
        self.user_vector_cache = LeastRecentlyUsedCache(settings.inference_cache_size)
        self._model_lock = threading.Lock()

    @classmethod
    def from_checkpoint(cls, checkpoint_path: Path, catalog: dict[int, CatalogItem], converter: HistoryToTextConverter, settings: RecommenderSettings) -> RecommendationService:
        """Rebuild the model from a checkpoint saved by the training pipeline."""
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Recommender checkpoint not found: {checkpoint_path}. Train the model first.")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        trained_settings = RecommenderSettings.model_validate(checkpoint["recommender_settings"])
        vocabulary = ItemVocabulary(checkpoint["item_ids"])
        missing_items = set(vocabulary.item_ids) - set(catalog)
        if missing_items:
            raise ValueError(f"The catalog is missing {len(missing_items)} items the model was trained on.")
        text_encoder = UserTextEncoder(trained_settings.text_encoder_model_name, trained_settings.text_encoder_pooling, trained_settings.max_text_tokens, trainable=False)
        if checkpoint["text_encoder_state"] is not None:
            text_encoder.load_state_dict(checkpoint["text_encoder_state"])
        model = GenRecStyleRecommender(text_encoder, len(vocabulary))
        model.scoring_head.load_state_dict(checkpoint["scoring_head_state"])
        logger.info("Loaded recommender checkpoint from epoch %s (validation MRR %.4f)", checkpoint["epoch"], checkpoint["validation_mrr"])
        return cls(model, vocabulary, catalog, converter, settings)

    @torch.inference_mode()
    def pooled_vectors_for_texts(self, user_texts: list[str]) -> tuple[torch.Tensor, list[bool]]:
        """Pooled vectors for texts, encoding only cache misses, in one batch."""
        cache_keys = [hash_text(text) for text in user_texts]
        cached_vectors = [self.user_vector_cache.get(key) for key in cache_keys]
        missing_positions = [position for position, vector in enumerate(cached_vectors) if vector is None]
        if missing_positions:
            with self._model_lock:
                new_vectors = self.model.text_encoder([user_texts[position] for position in missing_positions])
            for position, vector in zip(missing_positions, new_vectors):
                cached_vectors[position] = vector
                self.user_vector_cache.put(cache_keys[position], vector)
        from_cache = [position not in missing_positions for position in range(len(user_texts))]
        return torch.stack(cached_vectors), from_cache

    @torch.inference_mode()
    def score_user_texts(self, user_texts: list[str], batch_size: int = 64) -> torch.Tensor:
        """Full-catalog scores for many user texts (used by offline evaluation)."""
        score_batches = []
        for start in range(0, len(user_texts), batch_size):
            pooled_vectors, _ = self.pooled_vectors_for_texts(user_texts[start : start + batch_size])
            score_batches.append(self.model.scoring_head.score_all_items(pooled_vectors))
        return torch.cat(score_batches, dim=0) if score_batches else torch.zeros((0, len(self.vocabulary)))

    @torch.inference_mode()
    def recommend(self, requests: list[RecommendationRequest]) -> list[RecommendationResponse]:
        """Return top-N items for a batch of requests."""
        user_texts = [self.converter.build_user_history_text(request.history, request.context) for request in requests]
        pooled_vectors, from_cache = self.pooled_vectors_for_texts(user_texts)
        all_scores = self.model.scoring_head.score_all_items(pooled_vectors)
        responses = []
        for row, request in enumerate(requests):
            item_scores = all_scores[row].clone()
            if request.exclude_seen_items:
                seen_indices = [self.vocabulary.index_of(event.item_id) for event in request.history if event.item_id in self.vocabulary.index_by_item_id]
                if seen_indices:
                    item_scores[seen_indices] = float("-inf")
            top_n = min(request.top_n or self.settings.top_n, len(self.vocabulary))
            top_scores, top_indices = torch.topk(item_scores, top_n)
            responses.append(
                RecommendationResponse(
                    items=[self.describe_item(int(index), float(score)) for score, index in zip(top_scores, top_indices)],
                    user_text=user_texts[row],
                    from_cache=from_cache[row],
                )
            )
        return responses

    def describe_item(self, item_index: int, score: float) -> RecommendedItem:
        """Look up catalog details for a scored item."""
        catalog_item = self.catalog[self.vocabulary.item_id_at(item_index)]
        return RecommendedItem(item_id=catalog_item.item_id, title=catalog_item.title, genres=catalog_item.genres, score=round(score, 5))
