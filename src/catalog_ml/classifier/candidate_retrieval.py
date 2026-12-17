"""Shortlist candidate categories for a product by embedding similarity.

A real taxonomy has thousands of categories, which do not fit in one prompt.
We first pick the most similar leaf categories with a small sentence encoder,
then let the LLM choose among them. When the taxonomy has no more leaves than
the shortlist size, every leaf is a candidate and no encoder is needed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from catalog_ml.taxonomy.models import Category, TaxonomyVersion

TextEncodingFunction = Callable[[list[str]], np.ndarray]


def build_category_search_text(taxonomy_version: TaxonomyVersion, category: Category) -> str:
    """Combine a category's path, description and examples into one searchable text."""
    path_text = taxonomy_version.path_text(category.category_id)
    examples_text = ", ".join(category.examples)
    return f"{path_text}. {category.description} Examples: {examples_text}"


def selectable_categories(taxonomy_version: TaxonomyVersion) -> list[Category]:
    """Return the categories a product can be assigned to: the leaves of the tree."""
    return taxonomy_version.leaf_categories()


class CategoryCandidateRetriever:
    """Ranks leaf categories by cosine similarity between product and category embeddings."""

    def __init__(self, taxonomy_version: TaxonomyVersion, encode_texts: TextEncodingFunction | None) -> None:
        self.taxonomy_version = taxonomy_version
        self.categories = selectable_categories(taxonomy_version)
        self.encode_texts = encode_texts
        self._category_embeddings: np.ndarray | None = None

    def _get_category_embeddings(self, encode_texts: TextEncodingFunction) -> np.ndarray:
        """Encode category texts once, on first use."""
        if self._category_embeddings is None:
            category_texts = [build_category_search_text(self.taxonomy_version, category) for category in self.categories]
            self._category_embeddings = encode_texts(category_texts)
        return self._category_embeddings

    def top_candidates(self, product_text: str, candidate_count: int) -> list[Category]:
        """Return the ``candidate_count`` most similar leaf categories, best first."""
        if candidate_count >= len(self.categories):
            return list(self.categories)
        if self.encode_texts is None:
            raise ValueError("A text encoder is required when the taxonomy has more leaves than the shortlist size.")
        product_embedding = self.encode_texts([product_text])[0]
        similarity_scores = self._get_category_embeddings(self.encode_texts) @ product_embedding
        ranked_indices = np.argsort(-similarity_scores, kind="stable")[:candidate_count]
        return [self.categories[index] for index in ranked_indices]
