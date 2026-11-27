"""Tests for Evaluation metrics, calculations, and hyperparameter tuning."""

from __future__ import annotations

import math

from cinematch.dataset import Dataset
from cinematch.evaluation import (
    Evaluator,
    compute_mae,
    compute_ndcg_at_k,
    compute_precision_recall_at_k,
    compute_rmse,
    grid_search_cf,
)
from cinematch.models import Movie, Rating


def test_compute_rmse() -> None:
    actual = [4.0, 5.0, 2.0]
    pred = [3.0, 5.0, 4.0]
    # diffs: -1, 0, +2 -> sq diffs: 1, 0, 4 -> mean: 5/3 ≈ 1.6667 -> sqrt: ~1.29099
    rmse = compute_rmse(actual, pred)
    assert math.isclose(rmse, math.sqrt(5.0 / 3.0), rel_tol=1e-4)
    assert compute_rmse([], []) == 0.0


def test_compute_mae() -> None:
    actual = [4.0, 5.0, 2.0]
    pred = [3.0, 5.0, 4.0]
    # abs diffs: 1, 0, 2 -> mean: 3/3 = 1.0
    mae = compute_mae(actual, pred)
    assert math.isclose(mae, 1.0, rel_tol=1e-4)
    assert compute_mae([], []) == 0.0


def test_compute_precision_recall_at_k() -> None:
    recommended = [1, 2, 3, 4, 5]
    relevant = {2, 4, 6}
    # Hits in top 5: 2 and 4 (2 hits)
    # Precision@5: 2/5 = 0.4
    # Recall@5: 2/3 ≈ 0.6667
    p, r = compute_precision_recall_at_k(recommended, relevant, k=5)
    assert math.isclose(p, 0.4, rel_tol=1e-4)
    assert math.isclose(r, 2.0 / 3.0, rel_tol=1e-4)


def test_compute_ndcg_at_k() -> None:
    recommended = [1, 2, 3]
    # test ratings: item 1 is 5.0 (rel=1), item 2 is 2.0 (rel=0), item 3 is 4.5 (rel=1)
    test_ratings = {1: 5.0, 2: 2.0, 3: 4.5}
    # Hits at rank 0 (item 1) and rank 2 (item 3)
    # DCG = (2^1 - 1)/log2(2) + 0 + (2^1 - 1)/log2(4) = 1/1 + 1/2 = 1.5
    # Ideal: items 1 and 3 at ranks 0 and 1 -> IDCG = 1/log2(2) + 1/log2(3) = 1 + 1/1.58496 = 1.6309
    ndcg = compute_ndcg_at_k(recommended, test_ratings, k=3, threshold=4.0)
    assert 0.0 < ndcg <= 1.0


def test_evaluator_all_algorithms() -> None:
    movies = {
        1: Movie(1, "Movie 1", genres=["Sci-Fi"]),
        2: Movie(2, "Movie 2", genres=["Sci-Fi"]),
        3: Movie(3, "Movie 3", genres=["Action"]),
        4: Movie(4, "Movie 4", genres=["Action"]),
    }
    train_ratings = [
        Rating(1, 1, 5.0),
        Rating(1, 2, 4.0),
        Rating(2, 1, 4.0),
        Rating(2, 3, 5.0),
    ]
    test_ratings = [
        Rating(1, 3, 4.0),
        Rating(2, 2, 4.5),
    ]
    train_ds = Dataset(movies=movies, ratings=train_ratings)
    train_ds._reindex()

    evaluator = Evaluator(train_ds, test_ratings, k=2)
    results = evaluator.evaluate_all()

    assert len(results) == 5
    algo_names = {r.algorithm for r in results}
    assert algo_names == {"user-cf", "item-cf", "content", "hybrid", "popular"}
    for r in results:
        assert r.rmse >= 0.0
        assert 0.0 <= r.catalog_coverage <= 1.0


def test_grid_search_cf() -> None:
    movies = {1: Movie(1, "M1"), 2: Movie(2, "M2"), 3: Movie(3, "M3")}
    ratings = [
        Rating(1, 1, 5.0),
        Rating(1, 2, 4.0),
        Rating(2, 1, 4.0),
        Rating(2, 2, 5.0),
        Rating(2, 3, 3.0),
        Rating(3, 1, 2.0),
        Rating(3, 2, 3.0),
        Rating(3, 3, 4.0),
    ]
    ds = Dataset(movies=movies, ratings=ratings)
    ds._reindex()

    res = grid_search_cf(ds, k_values=[2], metrics=["cosine", "pearson"])
    assert "best_config" in res
    assert res["best_config"]["k"] == 2
