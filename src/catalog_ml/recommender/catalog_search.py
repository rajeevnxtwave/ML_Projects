"""Title search over the movie catalog, used to pick the titles in a viewer's history."""

from __future__ import annotations

import re
from collections.abc import Iterable

from catalog_ml.recommender.data_preparation import CatalogItem

TRAILING_ARTICLE_PATTERN = re.compile(r"^(.*), (The|A|An)$", re.IGNORECASE)


def natural_title(catalog_item: CatalogItem) -> str:
    """Title as people say it: 'Matrix, The (1999)' becomes 'The Matrix'."""
    display_title = catalog_item.display_title()
    match = TRAILING_ARTICLE_PATTERN.match(display_title)
    return f"{match.group(2)} {match.group(1)}" if match else display_title


def match_rank(catalog_item: CatalogItem, normalized_query: str) -> int | None:
    """0 for a title that starts with the query, 1 for a word that does, 2 for any other match, None for no match."""
    searchable_titles = [catalog_item.title.lower(), natural_title(catalog_item).lower()]
    if any(title.startswith(normalized_query) for title in searchable_titles):
        return 0
    if any(f" {normalized_query}" in title for title in searchable_titles):
        return 1
    if any(normalized_query in title for title in searchable_titles):
        return 2
    return None


def search_catalog(catalog_items: Iterable[CatalogItem], query: str, limit: int) -> list[CatalogItem]:
    """Return the items whose title matches the query, best matches first."""
    normalized_query = " ".join(query.lower().split())
    ranked_items = [(match_rank(item, normalized_query), item) for item in catalog_items]
    matching_items = [(rank, item) for rank, item in ranked_items if rank is not None]
    matching_items.sort(key=lambda rank_and_item: (rank_and_item[0], len(rank_and_item[1].title), rank_and_item[1].item_id))
    return [item for _, item in matching_items[:limit]]
