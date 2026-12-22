"""Unit tests for searching movie titles."""

from __future__ import annotations

import pytest

from catalog_ml.recommender.catalog_search import natural_title, search_catalog
from catalog_ml.recommender.data_preparation import CatalogItem

CATALOG = [
    CatalogItem(item_id=1, title="Matrix Reloaded, The (2003)", release_year=2003),
    CatalogItem(item_id=2, title="Matrix, The (1999)", release_year=1999),
    CatalogItem(item_id=3, title="Armitage: Dual Matrix (2002)", release_year=2002),
    CatalogItem(item_id=4, title="Bug's Life, A (1998)", release_year=1998),
]


@pytest.mark.parametrize(("item_index", "expected_title"), [(1, "The Matrix"), (3, "A Bug's Life"), (2, "Armitage: Dual Matrix")])
def test_natural_title_moves_the_article_to_the_front(item_index: int, expected_title: str) -> None:
    assert natural_title(CATALOG[item_index]) == expected_title


def test_search_puts_titles_that_start_with_the_query_first() -> None:
    assert [item.item_id for item in search_catalog(CATALOG, "matrix", limit=10)] == [2, 1, 3]


def test_search_understands_the_spoken_form_of_a_title() -> None:
    assert [item.item_id for item in search_catalog(CATALOG, "  The   MATRIX ", limit=1)] == [2]
    assert [item.item_id for item in search_catalog(CATALOG, "a bug", limit=10)] == [4]


def test_search_without_a_match_returns_nothing() -> None:
    assert search_catalog(CATALOG, "casablanca", limit=10) == []
