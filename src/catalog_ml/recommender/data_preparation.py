"""Load interaction data and build time-split training and evaluation examples.

The split is by time, never by random sampling: every interaction before
``validation_start`` is training data, the next slice is validation, and the
last slice is test. An example's history only contains events that happened
before its target, so no future information leaks into the input.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from catalog_ml.common.data_loading import DataFileError

RELEASE_YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")
REQUIRED_RATING_COLUMNS = {"userId", "movieId", "rating", "timestamp"}
REQUIRED_MOVIE_COLUMNS = {"movieId", "title", "genres"}
NO_GENRES_VALUE = "(no genres listed)"


class CatalogItem(BaseModel):
    """One item (movie) in the catalog."""

    item_id: int
    title: str
    release_year: int | None = None
    genres: list[str] = Field(default_factory=list)

    def display_title(self) -> str:
        """Title without the trailing '(year)'."""
        return RELEASE_YEAR_PATTERN.sub("", self.title).strip()


class HistoryEvent(BaseModel):
    """One past interaction of a user."""

    item_id: int
    timestamp: int
    rating: float | None = Field(default=None, ge=0, le=5)
    device: str | None = Field(default=None, max_length=40)


class UserContext(BaseModel):
    """The situation in which a recommendation is requested."""

    timestamp: int
    device: str | None = Field(default=None, max_length=40)


class RecommendationExample(BaseModel):
    """A user's history and context, and the item they engaged with next."""

    user_id: int
    history: list[HistoryEvent]
    context: UserContext
    target_item_id: int
    target_rating: float


class TimeSplit(BaseModel):
    """Examples for each split and the timestamps that separate them."""

    validation_start_timestamp: int
    test_start_timestamp: int
    train_examples: list[RecommendationExample]
    validation_examples: list[RecommendationExample]
    test_examples: list[RecommendationExample]
    items_seen_in_training: set[int]


def parse_release_year(title: str) -> int | None:
    """Return the year in a MovieLens title like 'Heat (1995)'."""
    match = RELEASE_YEAR_PATTERN.search(title)
    return int(match.group(1)) if match else None


def load_catalog(movies_path: Path) -> dict[int, CatalogItem]:
    """Read movies.csv into a dictionary keyed by item ID."""
    if not movies_path.exists():
        raise DataFileError(f"Movies file not found: {movies_path}")
    movies = pd.read_csv(movies_path)
    missing_columns = REQUIRED_MOVIE_COLUMNS - set(movies.columns)
    if missing_columns:
        raise DataFileError(f"{movies_path} is missing columns: {sorted(missing_columns)}")
    catalog: dict[int, CatalogItem] = {}
    for row in movies.itertuples(index=False):
        genres = [] if row.genres == NO_GENRES_VALUE else str(row.genres).split("|")
        catalog[int(row.movieId)] = CatalogItem(item_id=int(row.movieId), title=str(row.title), release_year=parse_release_year(str(row.title)), genres=genres)
    return catalog


def load_interactions(ratings_path: Path) -> pd.DataFrame:
    """Read ratings.csv, sorted by time. An optional 'device' column is kept."""
    if not ratings_path.exists():
        raise DataFileError(f"Ratings file not found: {ratings_path}")
    interactions = pd.read_csv(ratings_path)
    missing_columns = REQUIRED_RATING_COLUMNS - set(interactions.columns)
    if missing_columns:
        raise DataFileError(f"{ratings_path} is missing columns: {sorted(missing_columns)}")
    if "device" not in interactions.columns:
        interactions["device"] = None
    return interactions.sort_values(["timestamp", "userId", "movieId"], kind="stable").reset_index(drop=True)


def compute_time_cutoffs(interactions: pd.DataFrame, validation_fraction: float, test_fraction: float) -> tuple[int, int]:
    """Timestamps where validation and test begin, chosen so each slice holds the given share of interactions."""
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be below 1.")
    validation_start = int(interactions["timestamp"].quantile(1 - validation_fraction - test_fraction))
    test_start = int(interactions["timestamp"].quantile(1 - test_fraction))
    return validation_start, test_start


def history_event_from_row(row: pd.Series) -> HistoryEvent:
    """Convert one interaction row into a HistoryEvent."""
    device = row["device"] if isinstance(row["device"], str) else None
    return HistoryEvent(item_id=int(row["movieId"]), timestamp=int(row["timestamp"]), rating=float(row["rating"]), device=device)


def build_examples_for_period(
    interactions: pd.DataFrame,
    period_start: int | None,
    period_end: int | None,
    positive_rating_threshold: float,
    minimum_history_length: int,
    max_examples_per_user: int,
) -> list[RecommendationExample]:
    """One example per positive interaction inside [period_start, period_end), keeping each user's most recent ones."""
    examples: list[RecommendationExample] = []
    for user_id, user_rows in interactions.groupby("userId", sort=True):
        user_events = [history_event_from_row(row) for _, row in user_rows.iterrows()]
        user_examples: list[RecommendationExample] = []
        for event_index, event in enumerate(user_events):
            in_period = (period_start is None or event.timestamp >= period_start) and (period_end is None or event.timestamp < period_end)
            if not in_period or event.rating is None or event.rating < positive_rating_threshold:
                continue
            history = [past_event for past_event in user_events[:event_index] if past_event.timestamp < event.timestamp]
            if len(history) < minimum_history_length:
                continue
            user_examples.append(
                RecommendationExample(
                    user_id=int(user_id),
                    history=history,
                    context=UserContext(timestamp=event.timestamp, device=event.device),
                    target_item_id=event.item_id,
                    target_rating=event.rating,
                )
            )
        examples.extend(user_examples[-max_examples_per_user:])
    return examples


def build_time_split(
    interactions: pd.DataFrame,
    validation_fraction: float,
    test_fraction: float,
    positive_rating_threshold: float,
    minimum_history_length: int,
    max_examples_per_user: int,
) -> TimeSplit:
    """Split interactions by time and build examples for train, validation and test."""
    validation_start, test_start = compute_time_cutoffs(interactions, validation_fraction, test_fraction)
    shared_options = {
        "positive_rating_threshold": positive_rating_threshold,
        "minimum_history_length": minimum_history_length,
        "max_examples_per_user": max_examples_per_user,
    }
    training_interactions = interactions[interactions["timestamp"] < validation_start]
    return TimeSplit(
        validation_start_timestamp=validation_start,
        test_start_timestamp=test_start,
        train_examples=build_examples_for_period(interactions, None, validation_start, **shared_options),
        validation_examples=build_examples_for_period(interactions, validation_start, test_start, **shared_options),
        test_examples=build_examples_for_period(interactions, test_start, None, **shared_options),
        items_seen_in_training=set(training_interactions["movieId"].astype(int)),
    )


class ItemVocabulary:
    """Maps catalog item IDs to contiguous row indices of the item embedding table."""

    def __init__(self, item_ids: list[int]) -> None:
        self.item_ids = sorted(item_ids)
        self.index_by_item_id = {item_id: index for index, item_id in enumerate(self.item_ids)}

    def __len__(self) -> int:
        return len(self.item_ids)

    def index_of(self, item_id: int) -> int:
        """Row index of an item ID."""
        return self.index_by_item_id[item_id]

    def item_id_at(self, index: int) -> int:
        """Item ID of a row index."""
        return self.item_ids[index]
