"""Tests for Content-Based Recommender and pure-Python TF-IDF."""

from __future__ import annotations

from cinematch.content_based import ContentBasedRecommender, tokenize
from cinematch.dataset import Dataset
from cinematch.models import Movie, Rating
from cinematch.similarity import cosine_similarity


def test_tokenize_filters_stopwords() -> None:
    text = "The Matrix is a wonderful and futuristic cyberpunk action movie!"
    tokens = tokenize(text)
    assert "the" not in tokens
    assert "and" not in tokens
    assert "matrix" in tokens
    assert "cyberpunk" in tokens
    assert "action" in tokens


def test_tfidf_hand_calculated_example() -> None:
    # 2 documents:
    # d1: "space alien space" -> terms: space (2), alien (1). Length: 3
    # d2: "space drama" -> terms: space (1), drama (1). Length: 2
    # N = 2
    # df(space) = 2, df(alien) = 1, df(drama) = 1
    # idf(alien) = ln(3 / 2) + 1 = ln(1.5) + 1 ≈ 1.4054
    # idf(space) = ln(3 / 3) + 1 = ln(1.0) + 1 = 1.0
    movies = {
        1: Movie(1, "Doc 1", description="space alien space"),
        2: Movie(2, "Doc 2", description="space drama"),
    }
    ds = Dataset(movies=movies, ratings=[])
    cb = ContentBasedRecommender(ds)

    assert 1 in cb.movie_vectors
    assert 2 in cb.movie_vectors

    v1 = cb.movie_vectors[1]
    v2 = cb.movie_vectors[2]

    # Both share 'space', so cosine similarity must be positive
    sim = cosine_similarity(v1, v2)
    assert 0.0 < sim < 1.0


def test_content_recommendations_and_profile() -> None:
    movies = {
        1: Movie(
            1,
            "Interstellar",
            genres=["Sci-Fi", "Space"],
            description="astronauts in space",
        ),
        2: Movie(
            2,
            "Gravity",
            genres=["Sci-Fi", "Space"],
            description="astronauts trapped in space",
        ),
        3: Movie(
            3,
            "The Notebook",
            genres=["Romance", "Drama"],
            description="lovers in summer",
        ),
    }
    # User 1 rated Interstellar 5.0
    ratings = [Rating(1, 1, 5.0)]
    ds = Dataset(movies=movies, ratings=ratings)
    ds._reindex()

    cb = ContentBasedRecommender(ds)
    recs = cb.recommend(user_id=1, top_n=2, exclude_rated=True)

    assert len(recs) == 2
    # Gravity must be ranked above The Notebook
    assert recs[0].movie_id == 2
    assert recs[0].title == "Gravity"
    assert recs[0].confidence > recs[1].confidence


def test_similar_movies() -> None:
    movies = {
        1: Movie(1, "Toy Story", genres=["Animation", "Kids"]),
        2: Movie(2, "Toy Story 2", genres=["Animation", "Kids"]),
        3: Movie(3, "Psycho", genres=["Horror"]),
    }
    ds = Dataset(movies=movies, ratings=[])
    cb = ContentBasedRecommender(ds)

    sims = cb.similar_movies(movie_id=1, top_n=2)
    assert len(sims) == 2
    assert sims[0].movie_id == 2
