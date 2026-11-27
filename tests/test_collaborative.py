"""Tests for User-Based and Item-Based Collaborative Filtering."""

from __future__ import annotations

import pytest

from cinematch.collaborative import ItemBasedCF, UserBasedCF
from cinematch.dataset import Dataset
from cinematch.models import Movie, Rating


@pytest.fixture
def toy_matrix_dataset() -> Dataset:
    """Creates a tiny 3-user, 4-movie dataset with known matrix values.

    Ratings Matrix:
             m1   m2   m3   m4
        u1: 5.0  3.0  ?    1.0   (mean = 3.0)
        u2: 4.0  2.0  1.0  ?     (mean = 2.333)
        u3: 1.0  ?    5.0  4.0   (mean = 3.333)
    """
    movies = {
        1: Movie(1, "Movie 1"),
        2: Movie(2, "Movie 2"),
        3: Movie(3, "Movie 3"),
        4: Movie(4, "Movie 4"),
    }
    ratings = [
        Rating(1, 1, 5.0),
        Rating(1, 2, 3.0),
        Rating(1, 4, 1.0),
        Rating(2, 1, 4.0),
        Rating(2, 2, 2.0),
        Rating(2, 3, 1.0),
        Rating(3, 1, 1.0),
        Rating(3, 3, 5.0),
        Rating(3, 4, 4.0),
    ]
    ds = Dataset(movies=movies, ratings=ratings)
    ds._reindex()
    return ds


def test_user_cf_prediction_and_top_n(toy_matrix_dataset: Dataset) -> None:
    # User 1 has not rated m3. User 2 and User 3 rated m3.
    # User 1 & User 2: co-rated m1 (5, 4) and m2 (3, 2). High positive similarity.
    # User 1 & User 3: co-rated m1 (5, 1) and m4 (1, 4). Negative/low correlation.
    user_cf = UserBasedCF(toy_matrix_dataset, k=2, similarity_metric="cosine")
    pred_score, neighbors = user_cf.predict_rating(user_id=1, movie_id=3)

    assert 1.0 <= pred_score <= 5.0
    # Predict top recommendations for user 1 (must NOT include m1, m2, m4)
    recs = user_cf.recommend(user_id=1, top_n=5, exclude_rated=True)
    rec_ids = [r.movie_id for r in recs]
    assert 3 in rec_ids
    assert 1 not in rec_ids
    assert 2 not in rec_ids
    assert 4 not in rec_ids


def test_user_cf_cold_user() -> None:
    ds = Dataset(movies={1: Movie(1, "M1")}, ratings=[])
    ds._reindex()
    user_cf = UserBasedCF(ds)
    pred, neighbors = user_cf.predict_rating(user_id=999, movie_id=1)
    assert pred == ds.global_mean
    assert len(neighbors) == 0


def test_item_cf_prediction_and_top_n(toy_matrix_dataset: Dataset) -> None:
    item_cf = ItemBasedCF(toy_matrix_dataset, k=2)
    # User 1 has not rated m3
    pred_score, best_mid, sim = item_cf.predict_rating(user_id=1, movie_id=3)
    assert 1.0 <= pred_score <= 5.0

    recs = item_cf.recommend(user_id=1, top_n=5, exclude_rated=True)
    rec_ids = [r.movie_id for r in recs]
    assert 1 not in rec_ids
    assert 2 not in rec_ids
    assert 4 not in rec_ids


def test_item_cf_unrated_movie() -> None:
    movies = {1: Movie(1, "M1"), 2: Movie(2, "M2")}
    ratings = [Rating(1, 1, 4.0)]
    ds = Dataset(movies=movies, ratings=ratings)
    ds._reindex()

    item_cf = ItemBasedCF(ds)
    pred, best_mid, sim = item_cf.predict_rating(user_id=1, movie_id=2)
    assert pred == ds.user_means[1]
