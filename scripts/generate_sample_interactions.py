"""Generate a small synthetic watch-history dataset in MovieLens format.

Used by the tests and the smoke run, so they do not need the real MovieLens
download. Each synthetic user prefers two genres and mostly rates movies of
those genres highly, so a recommender has a real (if simple) signal to learn.
The ratings file also has a ``device`` column, which MovieLens does not have,
so the device part of the history-to-text converter is exercised.

Usage:
    python scripts/generate_sample_interactions.py --seed 42
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from catalog_ml.common.logging_setup import configure_logging, get_logger

logger = get_logger(__name__)

GENRES = ["Action", "Comedy", "Drama", "Horror", "Romance", "Sci-Fi", "Animation", "Documentary"]
TITLE_WORDS = ["Midnight", "River", "Echo", "Signal", "Garden", "Storm", "Harbor", "Lantern", "Orbit", "Paper", "Summit", "Velvet"]
DEVICES = ["tv", "mobile", "laptop", "tablet"]
START_TIMESTAMP = 1_600_000_000
SECONDS_PER_DAY = 86_400


def build_movies(movie_count: int, random_generator: random.Random) -> pd.DataFrame:
    """Create movies with one or two genres and a release year in the title."""
    rows = []
    for movie_id in range(1, movie_count + 1):
        genres = random_generator.sample(GENRES, k=random_generator.choice([1, 2]))
        title_words = random_generator.sample(TITLE_WORDS, k=2)
        year = random_generator.randint(1980, 2022)
        rows.append({"movieId": movie_id, "title": f"{' '.join(title_words)} {movie_id} ({year})", "genres": "|".join(genres)})
    return pd.DataFrame(rows)


def build_ratings(movies: pd.DataFrame, user_count: int, ratings_per_user: int, random_generator: random.Random) -> pd.DataFrame:
    """Create time-ordered ratings where users prefer their favourite genres."""
    rows = []
    movie_genres = {row.movieId: set(row.genres.split("|")) for row in movies.itertuples()}
    movie_ids = list(movie_genres)
    for user_id in range(1, user_count + 1):
        favourite_genres = set(random_generator.sample(GENRES, k=2))
        preferred_movie_ids = [movie_id for movie_id in movie_ids if movie_genres[movie_id] & favourite_genres]
        user_start = START_TIMESTAMP + random_generator.randint(0, 200) * SECONDS_PER_DAY
        chosen_movie_ids = random_generator.sample(preferred_movie_ids, k=min(len(preferred_movie_ids), int(ratings_per_user * 0.8)))
        chosen_movie_ids += random_generator.sample([m for m in movie_ids if m not in chosen_movie_ids], k=ratings_per_user - len(chosen_movie_ids))
        random_generator.shuffle(chosen_movie_ids)
        for position, movie_id in enumerate(chosen_movie_ids):
            likes_movie = bool(movie_genres[movie_id] & favourite_genres)
            rating = random_generator.choice([4.0, 4.5, 5.0]) if likes_movie else random_generator.choice([1.5, 2.0, 3.0])
            timestamp = user_start + position * random_generator.randint(1, 3) * SECONDS_PER_DAY + random_generator.randint(0, SECONDS_PER_DAY - 1)
            rows.append({"userId": user_id, "movieId": movie_id, "rating": rating, "timestamp": timestamp, "device": random_generator.choice(DEVICES)})
    return pd.DataFrame(rows).sort_values(["timestamp", "userId", "movieId"]).reset_index(drop=True)


def main() -> None:
    """Parse arguments and write ratings.csv and movies.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=Path("data/sample/movielens"))
    parser.add_argument("--movie-count", type=int, default=80)
    parser.add_argument("--user-count", type=int, default=40)
    parser.add_argument("--ratings-per-user", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    configure_logging()
    random_generator = random.Random(arguments.seed)
    movies = build_movies(arguments.movie_count, random_generator)
    ratings = build_ratings(movies, arguments.user_count, arguments.ratings_per_user, random_generator)
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    movies.to_csv(arguments.output_directory / "movies.csv", index=False)
    ratings.to_csv(arguments.output_directory / "ratings.csv", index=False)
    logger.info("Wrote %d movies and %d ratings to %s", len(movies), len(ratings), arguments.output_directory)


if __name__ == "__main__":
    main()
