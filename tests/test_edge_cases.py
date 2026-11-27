"""Additional unit tests covering edge cases for cold start, explanations, and diversity."""

from __future__ import annotations

from pathlib import Path

from cinematch.cold_start import ColdStartHandler
from cinematch.content_based import ContentBasedRecommender
from cinematch.dataset import Dataset, load_dataset
from cinematch.diversity import apply_mmr
from cinematch.explain import format_explanation
from cinematch.models import Movie, Recommendation, User


def test_user_model_empty() -> None:
    u = User(user_id=42)
    assert u.mean_rating == 0.0
    d = u.to_dict()
    assert d["user_id"] == 42
    assert d["ratings_count"] == 0


def test_cold_start_empty_inputs() -> None:
    movies = {1: Movie(1, "M1", genres=["Sci-Fi"])}
    ds = Dataset(movies=movies, ratings=[])
    ds._reindex()
    handler = ColdStartHandler(ds)

    recs_empty_genres = handler.recommend_for_new_user_by_genres([], top_n=2)
    assert len(recs_empty_genres) == 1

    recs_empty_ratings = handler.recommend_for_new_user_by_ratings({}, top_n=2)
    assert len(recs_empty_ratings) == 1

    # Empty movie tokens
    empty_m = Movie(2, "")
    assert handler.recommend_new_item_to_users(empty_m) == []


def test_explain_edge_cases() -> None:
    m = Movie(1, "M1", genres=["Action"])
    assert "score: 3.5★" in format_explanation(m, "unknown_algo", 3.5)
    assert "Frequently watched" in format_explanation(m, "item-cf", 4.0, {})
    assert "Popular among users" in format_explanation(m, "user-cf", 4.0, {})
    assert "Action" in format_explanation(m, "content", 4.0, {})
    assert "Highly rated" in format_explanation(m, "popular", 4.0, {})


def test_mmr_diversity_lambda_one() -> None:
    movies = {1: Movie(1, "M1"), 2: Movie(2, "M2")}
    ds = Dataset(movies=movies, ratings=[])
    cb = ContentBasedRecommender(ds)

    recs = [
        Recommendation(1, "M1", score=4.5, algorithm="test", explanation=""),
        Recommendation(2, "M2", score=4.0, algorithm="test", explanation=""),
    ]
    # lambda = 1.0 (pure relevance)
    reranked = apply_mmr(recs, cb, diversity_lambda=1.0, top_n=2)
    assert [r.movie_id for r in reranked] == [1, 2]

    # empty candidate
    assert apply_mmr([], cb) == []


def test_dataset_load_convenience(tmp_path: Path) -> None:
    import csv

    m_path = tmp_path / "movies.csv"
    r_path = tmp_path / "ratings.csv"
    with open(m_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["movieId", "title", "genres"])
        csv.writer(f).writerow([1, "Matrix", "Sci-Fi"])
    with open(r_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["userId", "movieId", "rating"])
        csv.writer(f).writerow([1, 1, 5.0])

    ds = load_dataset(tmp_path)
    assert len(ds.movies) == 1
    assert len(ds.ratings) == 1
    assert ds.get_user_rated_movies(1) == {1}
