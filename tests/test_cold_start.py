"""Tests for Cold-Start Handlers."""

from __future__ import annotations

import pytest

from cinematch.cold_start import ColdStartHandler
from cinematch.dataset import Dataset
from cinematch.models import Movie, Rating


@pytest.fixture
def cold_dataset() -> Dataset:
    movies = {
        1: Movie(
            1, "The Matrix", genres=["Sci-Fi", "Action"], description="cyberpunk world"
        ),
        2: Movie(
            2,
            "Interstellar",
            genres=["Sci-Fi", "Drama"],
            description="space black hole",
        ),
        3: Movie(
            3, "The Notebook", genres=["Romance", "Drama"], description="summer love"
        ),
        4: Movie(
            4,
            "Pride & Prejudice",
            genres=["Romance", "Drama"],
            description="period romance",
        ),
    }
    ratings = [
        Rating(1, 1, 5.0),
        Rating(1, 2, 4.5),
        Rating(2, 3, 5.0),
        Rating(2, 4, 4.0),
    ]
    ds = Dataset(movies=movies, ratings=ratings)
    ds._reindex()
    return ds


def test_cold_start_genre_onboarding(cold_dataset: Dataset) -> None:
    handler = ColdStartHandler(cold_dataset)
    # New user picks Romance
    recs = handler.recommend_for_new_user_by_genres(["Romance"], top_n=2)
    assert len(recs) == 2
    rec_titles = [r.title for r in recs]
    assert "The Notebook" in rec_titles or "Pride & Prejudice" in rec_titles


def test_cold_start_seed_ratings(cold_dataset: Dataset) -> None:
    handler = ColdStartHandler(cold_dataset)
    # New user rates The Matrix 5.0
    seed = {1: 5.0}
    recs = handler.recommend_for_new_user_by_ratings(seed, top_n=2)
    assert len(recs) > 0
    # Interstellar (also Sci-Fi) should be top
    assert recs[0].movie_id == 2


def test_cold_start_new_item_to_users(cold_dataset: Dataset) -> None:
    handler = ColdStartHandler(cold_dataset)
    # Brand new movie never rated by anyone
    new_movie = Movie(
        5, "Blade Runner", genres=["Sci-Fi", "Action"], description="cyberpunk dystopia"
    )
    matches = handler.recommend_new_item_to_users(new_movie, top_n_users=2)
    assert len(matches) > 0
    # User 1 who liked Matrix & Interstellar should be top user match
    top_user_id = matches[0][0]
    assert top_user_id == 1
