"""Unit tests for the history-to-text converter."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from catalog_ml.recommender.data_preparation import CatalogItem, HistoryEvent, UserContext
from catalog_ml.recommender.history_text import HistoryToTextConverter, build_item_text, describe_time_of_day, load_history_text_template

TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "prompts" / "user_history_text" / "v1.yaml"
MONDAY_9AM_UTC = 1_600_074_000  # 2020-09-14 09:00 UTC
DAY = 86_400


@pytest.fixture
def catalog() -> dict[int, CatalogItem]:
    return {
        1: CatalogItem(item_id=1, title="Space Story (1999)", release_year=1999, genres=["Sci-Fi", "Action"]),
        2: CatalogItem(item_id=2, title="Love Letter (2005)", release_year=2005, genres=["Romance"]),
        3: CatalogItem(item_id=3, title="Laugh Track (2010)", release_year=2010, genres=["Comedy"]),
        4: CatalogItem(item_id=4, title="Robot Uprising (2015)", release_year=2015, genres=["Sci-Fi"]),
        5: CatalogItem(item_id=5, title="Untitled", release_year=None, genres=[]),
    }


@pytest.fixture
def converter(catalog: dict[int, CatalogItem]) -> HistoryToTextConverter:
    return HistoryToTextConverter(load_history_text_template(TEMPLATE_PATH), catalog, positive_rating_threshold=4.0, recent_items_in_full=2, older_history_top_genres=2)


def make_history() -> list[HistoryEvent]:
    return [
        HistoryEvent(item_id=1, timestamp=MONDAY_9AM_UTC - 30 * DAY, rating=5.0),
        HistoryEvent(item_id=4, timestamp=MONDAY_9AM_UTC - 20 * DAY, rating=4.5),
        HistoryEvent(item_id=2, timestamp=MONDAY_9AM_UTC - 3 * DAY, rating=2.0),
        HistoryEvent(item_id=3, timestamp=MONDAY_9AM_UTC - 1 * DAY, rating=3.5),
    ]


def test_text_is_deterministic_and_independent_of_input_order(converter: HistoryToTextConverter) -> None:
    history = make_history()
    shuffled_history = history.copy()
    random.Random(7).shuffle(shuffled_history)
    context = UserContext(timestamp=MONDAY_9AM_UTC, device="tv")
    assert converter.build_user_history_text(history, context) == converter.build_user_history_text(shuffled_history, context)


def test_text_describes_context_recent_items_and_older_summary(converter: HistoryToTextConverter) -> None:
    text = converter.build_user_history_text(make_history(), UserContext(timestamp=MONDAY_9AM_UTC, device="tv"))
    expected_text = "\n".join(
        [
            "Context: it is morning on a Monday, and the member is using a tv.",
            "Recent activity: 2 titles rated in the past 7 days; last activity 1 day ago.",
            "Most recent titles, newest first:",
            "- Laugh Track (2010) [Comedy]: rated 3.5 of 5, thought it was okay",
            "- Love Letter (2005) [Romance]: rated 2 of 5, did not like it",
            "Earlier history: 2 more titles; liked genres were mostly Sci-Fi and Action.",
            "Task: recommend the title this member is most likely to watch and enjoy next.",
        ]
    )
    assert text == expected_text


def test_device_is_omitted_when_unknown(converter: HistoryToTextConverter) -> None:
    text = converter.build_user_history_text(make_history(), UserContext(timestamp=MONDAY_9AM_UTC))
    assert "using a" not in text


def test_new_user_text(converter: HistoryToTextConverter) -> None:
    text = converter.build_user_history_text([], UserContext(timestamp=MONDAY_9AM_UTC))
    assert "has not watched anything yet" in text
    assert "Most recent titles" not in text


def test_unrated_and_unknown_items_are_handled(converter: HistoryToTextConverter) -> None:
    history = [HistoryEvent(item_id=5, timestamp=MONDAY_9AM_UTC - DAY), HistoryEvent(item_id=999, timestamp=MONDAY_9AM_UTC - 2 * DAY, rating=4.0)]
    text = converter.build_user_history_text(history, UserContext(timestamp=MONDAY_9AM_UTC))
    assert "- Untitled\n" in text + "\n"
    assert "item 999" in text


@pytest.mark.parametrize(("hour", "expected_name"), [(0, "late night"), (5, "morning"), (12, "afternoon"), (17, "evening"), (23, "night")])
def test_time_of_day_buckets(hour: int, expected_name: str) -> None:
    template = load_history_text_template(TEMPLATE_PATH)
    assert describe_time_of_day(hour, template.time_of_day_hours) == expected_name


def test_item_text(catalog: dict[int, CatalogItem]) -> None:
    assert build_item_text(catalog[1]) == "Space Story (1999). Genres: Sci-Fi, Action."
