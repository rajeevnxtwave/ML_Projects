"""The "old way" baselines: popularity, item co-occurrence, and a feature-based LightGBM ranker.

All statistics come from training-period interactions only, so baselines see
exactly the same information as the GenRec-style model. Every recommender
returns a full-catalog score matrix so they are evaluated identically.
"""

from __future__ import annotations

from collections import Counter

import lightgbm
import numpy as np
import pandas as pd
from scipy import sparse

from catalog_ml.recommender.data_preparation import CatalogItem, ItemVocabulary, RecommendationExample

RECENT_HISTORY_ITEMS_FOR_COOCCURRENCE = 20
UNSCORED_ITEM_VALUE = -1e9
FEATURE_NAMES = ["log_item_popularity", "cooccurrence_score", "genre_affinity", "item_release_year", "user_history_length"]


def positive_item_indices(example: RecommendationExample, vocabulary: ItemVocabulary, positive_rating_threshold: float, recent_limit: int) -> list[int]:
    """Indices of the user's most recent liked items."""
    liked_events = [event for event in example.history if event.rating is not None and event.rating >= positive_rating_threshold]
    return [vocabulary.index_of(event.item_id) for event in liked_events[-recent_limit:] if event.item_id in vocabulary.index_by_item_id]


class PopularityRecommender:
    """Scores every item by how many positive interactions it had in training."""

    def __init__(self, training_interactions: pd.DataFrame, vocabulary: ItemVocabulary, positive_rating_threshold: float) -> None:
        positive_interactions = training_interactions[training_interactions["rating"] >= positive_rating_threshold]
        self.item_popularity = np.zeros(len(vocabulary), dtype=np.float64)
        for item_id, count in positive_interactions["movieId"].value_counts().items():
            if int(item_id) in vocabulary.index_by_item_id:
                self.item_popularity[vocabulary.index_of(int(item_id))] = count

    def score_examples(self, examples: list[RecommendationExample]) -> np.ndarray:
        """Same popularity scores for every example."""
        return np.tile(self.item_popularity, (len(examples), 1))


class ItemCooccurrenceRecommender:
    """Scores items by how often they were liked by the same users as the user's recent liked items."""

    def __init__(self, training_interactions: pd.DataFrame, vocabulary: ItemVocabulary, positive_rating_threshold: float) -> None:
        self.vocabulary = vocabulary
        self.positive_rating_threshold = positive_rating_threshold
        positive_interactions = training_interactions[training_interactions["rating"] >= positive_rating_threshold]
        positive_interactions = positive_interactions[positive_interactions["movieId"].isin(vocabulary.index_by_item_id)]
        user_codes, _ = pd.factorize(positive_interactions["userId"])
        item_indices = positive_interactions["movieId"].map(vocabulary.index_by_item_id).to_numpy()
        user_item_matrix = sparse.csr_matrix((np.ones(len(item_indices)), (user_codes, item_indices)), shape=(user_codes.max() + 1 if len(user_codes) else 0, len(vocabulary)))
        cooccurrence = (user_item_matrix.T @ user_item_matrix).tocsr()
        cooccurrence.setdiag(0)
        cooccurrence.eliminate_zeros()
        self.cooccurrence_matrix = cooccurrence

    def score_example(self, example: RecommendationExample) -> np.ndarray:
        """Co-occurrence scores for one example."""
        history_indices = positive_item_indices(example, self.vocabulary, self.positive_rating_threshold, RECENT_HISTORY_ITEMS_FOR_COOCCURRENCE)
        if not history_indices:
            return np.zeros(len(self.vocabulary))
        return np.asarray(self.cooccurrence_matrix[history_indices].sum(axis=0)).ravel()

    def score_examples(self, examples: list[RecommendationExample]) -> np.ndarray:
        """Co-occurrence scores for many examples."""
        return np.vstack([self.score_example(example) for example in examples]) if examples else np.zeros((0, len(self.vocabulary)))


class FeatureBasedRanker:
    """A LightGBM LambdaRank model on a few hand-made features, over popularity + co-occurrence candidates."""

    def __init__(
        self,
        popularity: PopularityRecommender,
        cooccurrence: ItemCooccurrenceRecommender,
        catalog: dict[int, CatalogItem],
        vocabulary: ItemVocabulary,
        positive_rating_threshold: float,
        candidate_count: int,
        random_seed: int,
    ) -> None:
        self.popularity = popularity
        self.cooccurrence = cooccurrence
        self.vocabulary = vocabulary
        self.positive_rating_threshold = positive_rating_threshold
        self.candidate_count = candidate_count
        self.random_seed = random_seed
        self.item_genres = [set(catalog[item_id].genres) for item_id in vocabulary.item_ids]
        self.item_release_years = np.array([catalog[item_id].release_year or 0 for item_id in vocabulary.item_ids], dtype=np.float64)
        self.model: lightgbm.LGBMRanker | None = None

    def select_candidates(self, popularity_scores: np.ndarray, cooccurrence_scores: np.ndarray) -> np.ndarray:
        """Union of the top items by popularity and by co-occurrence."""
        half_count = self.candidate_count // 2
        top_popular = np.argsort(-popularity_scores, kind="stable")[:half_count]
        top_cooccurring = np.argsort(-cooccurrence_scores, kind="stable")[:half_count]
        return np.unique(np.concatenate([top_popular, top_cooccurring]))

    def genre_affinity(self, example: RecommendationExample, candidate_indices: np.ndarray) -> np.ndarray:
        """Share of the user's liked-genre mentions that each candidate's genres account for."""
        liked_genre_counts: Counter[str] = Counter()
        for history_index in positive_item_indices(example, self.vocabulary, self.positive_rating_threshold, len(example.history)):
            liked_genre_counts.update(self.item_genres[history_index])
        total_mentions = sum(liked_genre_counts.values()) or 1
        return np.array([sum(liked_genre_counts[genre] for genre in self.item_genres[index]) / total_mentions for index in candidate_indices])

    def build_features(self, example: RecommendationExample) -> tuple[np.ndarray, np.ndarray]:
        """Return (candidate indices, feature matrix) for one example."""
        popularity_scores = self.popularity.item_popularity
        cooccurrence_scores = self.cooccurrence.score_example(example)
        candidate_indices = self.select_candidates(popularity_scores, cooccurrence_scores)
        features = np.column_stack(
            [
                np.log1p(popularity_scores[candidate_indices]),
                cooccurrence_scores[candidate_indices],
                self.genre_affinity(example, candidate_indices),
                self.item_release_years[candidate_indices],
                np.full(len(candidate_indices), len(example.history), dtype=np.float64),
            ]
        )
        return candidate_indices, features

    def fit(self, training_examples: list[RecommendationExample]) -> None:
        """Train LambdaRank on examples whose target is among the candidates."""
        feature_blocks, label_blocks, group_sizes = [], [], []
        for example in training_examples:
            candidate_indices, features = self.build_features(example)
            labels = (candidate_indices == self.vocabulary.index_of(example.target_item_id)).astype(int)
            if labels.sum() == 0:
                continue
            feature_blocks.append(features)
            label_blocks.append(labels)
            group_sizes.append(len(candidate_indices))
        if not group_sizes:
            raise ValueError("No training example had its target among the candidates; increase baseline_candidate_count.")
        self.model = lightgbm.LGBMRanker(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=self.random_seed, deterministic=True, force_row_wise=True, verbose=-1)
        self.model.fit(pd.DataFrame(np.vstack(feature_blocks), columns=FEATURE_NAMES), np.concatenate(label_blocks), group=group_sizes)

    def score_examples(self, examples: list[RecommendationExample]) -> np.ndarray:
        """Full-catalog scores: model scores for candidates, a very low value elsewhere."""
        if self.model is None:
            raise RuntimeError("Call fit() before score_examples().")
        all_scores = np.full((len(examples), len(self.vocabulary)), UNSCORED_ITEM_VALUE)
        for row, example in enumerate(examples):
            candidate_indices, features = self.build_features(example)
            all_scores[row, candidate_indices] = self.model.predict(pd.DataFrame(features, columns=FEATURE_NAMES))
        return all_scores
