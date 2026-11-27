"""Tests for Hybrid Recommender."""

from __future__ import annotations

import pytest

from cinematch.dataset import Dataset
from cinematch.hybrid import HybridRecommender
from cinematch.models import Movie, Rating


@pytest.fixture
def hybrid_dataset() -> Dataset:
    movies = {
        1: Movie(1, "Movie 1", genres=["Sci-Fi"]),
        2: Movie(2, "Movie 2", genres=["Sci-Fi"]),
        3: Movie(3, "Movie 3", genres=["Romance"]),
    }
    ratings = [
        Rating(1, 1, 5.0),
        Rating(2, 1, 5.0),
        Rating(2, 2, 4.0),
    ]
    ds = Dataset(movies=movies, ratings=ratings)
    ds._reindex()
    return ds


def test_hybrid_alpha_blending(hybrid_dataset: Dataset) -> None:
    # alpha = 1.0 (pure CF)
    h_cf = HybridRecommender(hybrid_dataset, alpha=1.0)
    recs_cf = h_cf.recommend(user_id=1, top_n=2)
    assert len(recs_cf) > 0

    # alpha = 0.0 (pure Content)
    h_cb = HybridRecommender(hybrid_dataset, alpha=0.0)
    recs_cb = h_cb.recommend(user_id=1, top_n=2)
    assert len(recs_cb) > 0

    # alpha = 0.5 (blend)
    h_blend = HybridRecommender(hybrid_dataset, alpha=0.5)
    recs_blend = h_blend.recommend(user_id=1, top_n=2)

    assert len(recs_blend) > 0
    assert recs_blend[0].algorithm == "hybrid"


def test_hybrid_graceful_fallback(hybrid_dataset: Dataset) -> None:
    # User with no ratings (cold user)
    h = HybridRecommender(hybrid_dataset, alpha=0.5)
    score, explanation = h.predict_score(user_id=999, movie_id=2)
    # Should fall back gracefully to baseline without crashing
    assert 1.0 <= score <= 5.0
