"""Tests for dataset loading, parsing, validation, and train/test split."""

from __future__ import annotations

import csv
from pathlib import Path

from cinematch.dataset import (
    Dataset,
    load_movies_csv,
    load_ratings_csv,
    train_test_split,
)
from cinematch.models import Movie, Rating


def test_load_movies_cinematch_format(tmp_path: Path) -> None:
    movies_csv = tmp_path / "movies.csv"
    with open(movies_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["movieId", "title", "year", "genres", "description", "tags"])
        writer.writerow(
            [1, "Matrix", 1999, "Action|Sci-Fi", "Cyberpunk hero", "neo,virtual"]
        )
        writer.writerow([2, "Inception", 2010, "Action|Thriller", "Dreams", "nolan"])

    movies = load_movies_csv(movies_csv)
    assert len(movies) == 2
    assert movies[1].title == "Matrix"
    assert movies[1].year == 1999
    assert movies[1].genres == ["Action", "Sci-Fi"]
    assert "neo" in movies[1].tags


def test_load_movies_movielens_format(tmp_path: Path) -> None:
    # MovieLens format: movieId, title with (year), genres
    movies_csv = tmp_path / "movies.csv"
    with open(movies_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["movieId", "title", "genres"])
        writer.writerow(
            [10, "Toy Story (1995)", "Adventure|Animation|Children|Comedy|Fantasy"]
        )
        writer.writerow([20, "GoldenEye (1995)", "Action|Adventure|Thriller"])

    movies = load_movies_csv(movies_csv)
    assert len(movies) == 2
    assert movies[10].year == 1995
    assert "Animation" in movies[10].genres


def test_load_ratings_deduplication_and_clamping(tmp_path: Path) -> None:
    ratings_csv = tmp_path / "ratings.csv"
    with open(ratings_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["userId", "movieId", "rating", "timestamp"])
        # Rating out of bounds (< 1.0 clamped to 1.0, > 5.0 clamped to 5.0)
        writer.writerow([1, 10, 0.5, 100])
        writer.writerow([1, 20, 7.5, 100])
        # Duplicate for (1, 10) with newer timestamp
        writer.writerow([1, 10, 4.0, 200])

    ratings = load_ratings_csv(ratings_csv)
    assert len(ratings) == 2

    r_map = {(r.user_id, r.movie_id): r.rating for r in ratings}
    assert r_map[(1, 10)] == 4.0
    assert r_map[(1, 20)] == 5.0  # clamped


def test_train_test_split_no_leakage(tmp_path: Path) -> None:
    movies = {
        1: Movie(1, "Movie 1"),
        2: Movie(2, "Movie 2"),
        3: Movie(3, "Movie 3"),
        4: Movie(4, "Movie 4"),
        5: Movie(5, "Movie 5"),
    }
    # User 1 has 5 ratings, User 2 has 4 ratings
    ratings = [
        Rating(1, 1, 5.0, 1),
        Rating(1, 2, 4.0, 2),
        Rating(1, 3, 3.0, 3),
        Rating(1, 4, 4.0, 4),
        Rating(1, 5, 5.0, 5),
        Rating(2, 1, 3.0, 1),
        Rating(2, 2, 2.0, 2),
        Rating(2, 3, 4.0, 3),
        Rating(2, 4, 5.0, 4),
    ]
    ds = Dataset(movies=movies, ratings=ratings)
    ds._reindex()

    train_ds, test_ratings = train_test_split(ds, test_ratio=0.25, seed=42)

    # Check partition disjointness
    train_pairs = {(r.user_id, r.movie_id) for r in train_ds.ratings}
    test_pairs = {(r.user_id, r.movie_id) for r in test_ratings}

    assert len(train_pairs.intersection(test_pairs)) == 0
    assert len(train_pairs) + len(test_pairs) == len(ratings)

    # Determinism with same seed
    train_ds_2, test_ratings_2 = train_test_split(ds, test_ratio=0.25, seed=42)
    assert {(r.user_id, r.movie_id) for r in test_ratings_2} == test_pairs


def test_dataset_all_genres() -> None:
    movies = {
        1: Movie(1, "M1", genres=["Sci-Fi", "Action"]),
        2: Movie(2, "M2", genres=["Drama", "Action"]),
    }
    ds = Dataset(movies=movies, ratings=[])
    assert ds.all_genres == ["Action", "Drama", "Sci-Fi"]
