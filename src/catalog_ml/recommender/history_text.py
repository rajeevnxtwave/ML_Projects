"""Convert a user's history and context into natural language (GenRec-style verbalization).

The wording lives in a versioned YAML template (``prompts/user_history_text``).
The converter is deterministic: events are sorted by (timestamp, item_id),
genre ties are broken alphabetically, and nothing depends on the wall clock.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel

from catalog_ml.recommender.data_preparation import CatalogItem, HistoryEvent, UserContext

SECONDS_PER_DAY = 86_400
RECENT_ACTIVITY_WINDOW_DAYS = 7
DISLIKED_RATING_MAXIMUM = 2.5


class HistoryTextTemplate(BaseModel):
    """A loaded history-to-text template."""

    version: str
    description: str
    template: str
    time_of_day_hours: dict[str, tuple[int, int]]
    liked_label: str
    disliked_label: str
    neutral_label: str


def load_history_text_template(template_path: Path) -> HistoryTextTemplate:
    """Read a template file; the version is the file name (for example 'v1')."""
    if not template_path.exists():
        raise FileNotFoundError(f"History text template not found: {template_path}")
    raw_template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    return HistoryTextTemplate(version=template_path.stem, **raw_template)


def describe_time_of_day(hour: int, time_of_day_hours: dict[str, tuple[int, int]]) -> str:
    """Name of the part of the day that contains ``hour``."""
    for name, (start_hour, end_hour) in time_of_day_hours.items():
        if start_hour <= hour < end_hour:
            return name
    return "an unknown time"


def count_recent_events(history: list[HistoryEvent], reference_timestamp: int) -> int:
    """Number of events in the last week before the reference time."""
    window_start = reference_timestamp - RECENT_ACTIVITY_WINDOW_DAYS * SECONDS_PER_DAY
    return sum(1 for event in history if window_start <= event.timestamp < reference_timestamp)


def top_liked_genres(events: list[HistoryEvent], catalog: dict[int, CatalogItem], positive_rating_threshold: float, genre_count: int) -> list[str]:
    """Most frequent genres among liked items; ties broken alphabetically."""
    genre_counter: Counter[str] = Counter()
    for event in events:
        if event.rating is not None and event.rating >= positive_rating_threshold and event.item_id in catalog:
            genre_counter.update(catalog[event.item_id].genres)
    ranked_genres = sorted(genre_counter.items(), key=lambda genre_and_count: (-genre_and_count[1], genre_and_count[0]))
    return [genre for genre, _ in ranked_genres[:genre_count]]


def join_with_and(words: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    if len(words) <= 1:
        return "".join(words)
    return f"{', '.join(words[:-1])} and {words[-1]}"


class HistoryToTextConverter:
    """Builds the natural-language description of a user that the recommender reads."""

    def __init__(
        self,
        template: HistoryTextTemplate,
        catalog: dict[int, CatalogItem],
        positive_rating_threshold: float,
        recent_items_in_full: int,
        older_history_top_genres: int,
    ) -> None:
        self.template = template
        self.catalog = catalog
        self.positive_rating_threshold = positive_rating_threshold
        self.recent_items_in_full = recent_items_in_full
        self.older_history_top_genres = older_history_top_genres
        self._compiled_template = Environment(undefined=StrictUndefined, autoescape=False, trim_blocks=False).from_string(template.template)

    def describe_opinion(self, rating: float | None) -> str | None:
        """Turn a rating into 'liked it', 'did not like it' or 'thought it was okay'."""
        if rating is None:
            return None
        if rating >= self.positive_rating_threshold:
            return self.template.liked_label
        if rating <= DISLIKED_RATING_MAXIMUM:
            return self.template.disliked_label
        return self.template.neutral_label

    def describe_recent_item(self, event: HistoryEvent) -> dict[str, object]:
        """Template values for one recent item."""
        catalog_item = self.catalog.get(event.item_id)
        rating_text = None if event.rating is None else f"{event.rating:g}"
        return {
            "title": catalog_item.display_title() if catalog_item else f"item {event.item_id}",
            "release_year": catalog_item.release_year if catalog_item else None,
            "genres": ", ".join(catalog_item.genres) if catalog_item else "",
            "rating": rating_text,
            "opinion": self.describe_opinion(event.rating),
        }

    def build_user_history_text(self, history: list[HistoryEvent], context: UserContext) -> str:
        """Return the natural-language description of a user's history and context."""
        ordered_history = sorted(history, key=lambda event: (event.timestamp, event.item_id))
        recent_events = list(reversed(ordered_history[-self.recent_items_in_full :])) if ordered_history else []
        older_events = ordered_history[: -self.recent_items_in_full] if len(ordered_history) > self.recent_items_in_full else []
        context_time = datetime.fromtimestamp(context.timestamp, tz=UTC)
        days_since_last_event = (context.timestamp - ordered_history[-1].timestamp) // SECONDS_PER_DAY if ordered_history else 0
        rendered_text = self._compiled_template.render(
            time_of_day=describe_time_of_day(context_time.hour, self.template.time_of_day_hours),
            day_of_week=context_time.strftime("%A"),
            device=context.device,
            history_length=len(ordered_history),
            events_in_last_week=count_recent_events(ordered_history, context.timestamp),
            days_since_last_event=max(0, int(days_since_last_event)),
            recent_items=[self.describe_recent_item(event) for event in recent_events],
            older_item_count=len(older_events),
            older_liked_genres=join_with_and(top_liked_genres(older_events, self.catalog, self.positive_rating_threshold, self.older_history_top_genres)),
        )
        return normalize_blank_lines(rendered_text)


def normalize_blank_lines(text: str) -> str:
    """Strip trailing spaces and drop empty lines so formatting is stable."""
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def build_item_text(catalog_item: CatalogItem) -> str:
    """Natural-language description of a catalog item, used to initialize its embedding."""
    year_text = f" ({catalog_item.release_year})" if catalog_item.release_year else ""
    genres_text = f" Genres: {', '.join(catalog_item.genres)}." if catalog_item.genres else ""
    return f"{catalog_item.display_title()}{year_text}.{genres_text}"
