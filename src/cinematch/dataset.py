"""Dataset loading, validation, and train/test splitting for CineMatch.

Supports both the bundled CineMatch format (with descriptions and tags)
and standard MovieLens format (ml-latest-small).
"""

from __future__ import annotations

import csv
import logging
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from cinematch.config import DEFAULT_SEED, MAX_RATING, MIN_RATING
from cinematch.models import Movie, Rating

logger = logging.getLogger(__name__)

YEAR_PATTERN = re.compile(r"\((\d{4})\)")


@dataclass
class Dataset:
    """In-memory recommendation dataset.

    Attributes:
        movies: Mapping from movie_id to Movie object.
        ratings: List of Rating objects.
        user_ratings: Mapping user_id -> {movie_id: rating_value}.
        movie_ratings: Mapping movie_id -> {user_id: rating_value}.
        user_means: Precalculated mean rating per user.
        movie_means: Precalculated mean rating per movie.
        global_mean: Overall average rating across all ratings in the dataset.
    """

    movies: dict[int, Movie] = field(default_factory=dict)
    ratings: list[Rating] = field(default_factory=list)
    user_ratings: dict[int, dict[int, float]] = field(default_factory=dict)
    movie_ratings: dict[int, dict[int, float]] = field(default_factory=dict)
    user_means: dict[int, float] = field(default_factory=dict)
    movie_means: dict[int, float] = field(default_factory=dict)
    global_mean: float = 3.5

    def __post_init__(self) -> None:
        """Compute aggregate indices and averages if ratings are populated."""
        if self.ratings and not self.user_ratings:
            self._reindex()

    def _reindex(self) -> None:
        """Rebuild internal user/movie lookup maps and mean caches."""
        u_ratings: dict[int, dict[int, float]] = {}
        m_ratings: dict[int, dict[int, float]] = {}
        total_sum = 0.0

        for r in self.ratings:
            u_ratings.setdefault(r.user_id, {})[r.movie_id] = r.rating
            m_ratings.setdefault(r.movie_id, {})[r.user_id] = r.rating
            total_sum += r.rating

        self.user_ratings = u_ratings
        self.movie_ratings = m_ratings
        self.global_mean = total_sum / len(self.ratings) if self.ratings else 3.5

        self.user_means = {
            u: sum(ratings.values()) / len(ratings)
            for u, ratings in u_ratings.items()
            if ratings
        }
        self.movie_means = {
            m: sum(ratings.values()) / len(ratings)
            for m, ratings in m_ratings.items()
            if ratings
        }

    @property
    def all_genres(self) -> list[str]:
        """Return a sorted list of unique genres present in catalog."""
        genre_set: set[str] = set()
        for movie in self.movies.values():
            for g in movie.genres:
                if g and g != "(no genres listed)":
                    genre_set.add(g)
        return sorted(genre_set)

    def get_user_rated_movies(self, user_id: int) -> set[int]:
        """Return the set of movie IDs rated by the user."""
        return set(self.user_ratings.get(user_id, {}).keys())


def load_movies_csv(path: Path | str) -> dict[int, Movie]:
    """Load and parse movies from a CSV file.

    Accepts both CineMatch format (movieId,title,year,genres,description,tags)
    and MovieLens format (movieId,title,genres).

    Args:
        path: File path to movies.csv.

    Returns:
        dict[int, Movie]: Dictionary mapping movie_id to Movie.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Movies file not found: {path}")

    movies: dict[int, Movie] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return movies

        headers = {h.strip().lower(): h for h in reader.fieldnames}
        has_year = "year" in headers
        has_desc = "description" in headers
        has_tags = "tags" in headers

        for row in reader:
            try:
                raw_id = row.get(headers.get("movieid", "movieId"), "").strip()
                if not raw_id:
                    continue
                movie_id = int(raw_id)

                title_raw = row.get(headers.get("title", "title"), "").strip()
                genres_raw = row.get(headers.get("genres", "genres"), "").strip()
                genres = [g.strip() for g in genres_raw.split("|") if g.strip()]

                # Extract year if available as column or inside title
                year: int | None = None
                clean_title = title_raw
                if has_year and row.get(headers["year"]):
                    try:
                        year = int(row[headers["year"]].strip())
                    except ValueError:
                        year = None
                else:
                    match = YEAR_PATTERN.search(title_raw)
                    if match:
                        year = int(match.group(1))

                desc = row.get(headers["description"], "").strip() if has_desc else ""
                tags_raw = row.get(headers["tags"], "").strip() if has_tags else ""
                tags = [t.strip() for t in tags_raw.split(",") if t.strip()]

                movies[movie_id] = Movie(
                    movie_id=movie_id,
                    title=clean_title,
                    year=year,
                    genres=genres,
                    description=desc,
                    tags=tags,
                )
            except (ValueError, KeyError) as e:
                logger.debug("Skipping invalid movie row: %s (%s)", row, e)
                continue

    return movies


def load_ratings_csv(
    path: Path | str,
    valid_movie_ids: set[int] | None = None,
) -> list[Rating]:
    """Load and parse ratings from a CSV file.

    Handles deduplication (retaining latest rating for user-movie pairs)
    and validates rating bounds [1.0, 5.0].

    Args:
        path: File path to ratings.csv.
        valid_movie_ids: Optional set of movie IDs to filter against.

    Returns:
        list[Rating]: Filtered, validated ratings.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Ratings file not found: {path}")

    # Map (user_id, movie_id) -> Rating to resolve duplicates cleanly
    ratings_map: dict[tuple[int, int], Rating] = {}

    with open(path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []

        headers = {h.strip().lower(): h for h in reader.fieldnames}
        u_key = headers.get("userid", "userId")
        m_key = headers.get("movieid", "movieId")
        r_key = headers.get("rating", "rating")
        t_key = headers.get("timestamp", "timestamp")

        for row in reader:
            try:
                u_str = row.get(u_key, "").strip()
                m_str = row.get(m_key, "").strip()
                r_str = row.get(r_key, "").strip()
                if not u_str or not m_str or not r_str:
                    continue

                user_id = int(u_str)
                movie_id = int(m_str)
                rating_val = float(r_str)

                # Clamp rating into valid range [MIN_RATING, MAX_RATING]
                rating_val = max(MIN_RATING, min(MAX_RATING, rating_val))

                if valid_movie_ids is not None and movie_id not in valid_movie_ids:
                    continue

                ts = 0
                if t_key and row.get(t_key):
                    try:
                        ts = int(row[t_key].strip())
                    except ValueError:
                        ts = 0

                pair = (user_id, movie_id)
                # If duplicate exists, keep the one with newer or equal timestamp
                if pair not in ratings_map or ts >= ratings_map[pair].timestamp:
                    ratings_map[pair] = Rating(
                        user_id=user_id,
                        movie_id=movie_id,
                        rating=rating_val,
                        timestamp=ts,
                    )
            except (ValueError, KeyError) as e:
                logger.debug("Skipping invalid rating row: %s (%s)", row, e)
                continue

    return list(ratings_map.values())


def load_dataset(
    dataset_dir_or_movies: Path | str,
    ratings_path: Path | str | None = None,
) -> Dataset:
    """Convenience function to load a complete Dataset.

    Can be called either with a directory containing movies.csv and ratings.csv,
    or with explicit paths to both files.

    Args:
        dataset_dir_or_movies: Directory or path to movies.csv.
        ratings_path: Path to ratings.csv if first argument is a file.

    Returns:
        Dataset: Initialized dataset.
    """
    first_path = Path(dataset_dir_or_movies)
    if first_path.is_dir():
        m_path = first_path / "movies.csv"
        r_path = first_path / "ratings.csv"
    else:
        m_path = first_path
        if ratings_path is None:
            r_path = first_path.parent / "ratings.csv"
        else:
            r_path = Path(ratings_path)

    movies = load_movies_csv(m_path)
    ratings = load_ratings_csv(r_path, valid_movie_ids=set(movies.keys()))

    ds = Dataset(movies=movies, ratings=ratings)
    ds._reindex()
    return ds


def train_test_split(
    dataset: Dataset,
    test_ratio: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> tuple[Dataset, list[Rating]]:
    r"""Split dataset ratings into train Dataset and test ratings without data leakage.

    Splits ratings per-user to ensure users in the test set also have history
    in the training set, which prevents cold-start evaluation anomalies.
    Users with fewer than 2 ratings have all ratings retained in the train set.

    Formula & Logic:
        For each user u with ratings R_u:
            k = floor(|R_u| * test_ratio)
            Test ratings = sample of size k
            Train ratings = R_u \ Test ratings

    Args:
        dataset: The full input Dataset.
        test_ratio: Fraction of ratings to allocate to the test set (0.0 < test_ratio < 1.0).
        seed: Random seed for reproducibility.

    Returns:
        tuple[Dataset, list[Rating]]: (train_dataset, test_ratings)
    """
    rng = random.Random(seed)
    train_ratings: list[Rating] = []
    test_ratings: list[Rating] = []

    # Group ratings by user
    user_grouped: dict[int, list[Rating]] = {}
    for r in dataset.ratings:
        user_grouped.setdefault(r.user_id, []).append(r)

    # Sort users deterministically
    for user_id in sorted(user_grouped.keys()):
        user_rats = list(user_grouped[user_id])
        # Sort user ratings deterministically by (timestamp, movie_id)
        user_rats.sort(key=lambda x: (x.timestamp, x.movie_id))

        if len(user_rats) < 2 or test_ratio <= 0.0:
            train_ratings.extend(user_rats)
            continue

        test_count = max(1, int(len(user_rats) * test_ratio))
        # Ensure at least 1 rating stays in train set
        test_count = min(test_count, len(user_rats) - 1)

        # Pick random test indices without replacement
        indices = list(range(len(user_rats)))
        rng.shuffle(indices)
        test_idx_set = set(indices[:test_count])

        for idx, rating in enumerate(user_rats):
            if idx in test_idx_set:
                test_ratings.append(rating)
            else:
                train_ratings.append(rating)

    train_ds = Dataset(movies=dataset.movies, ratings=train_ratings)
    train_ds._reindex()
    return train_ds, test_ratings
