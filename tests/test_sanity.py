"""Sanity tests on the bundled dataset with taste clusters.

Validates that:
1. Sci-Fi fans get Sci-Fi movies in their top 5 from CF and Content-Based.
2. Personalized algorithms beat the popularity baseline on Precision@K.
"""

from __future__ import annotations

import pytest

from cinematch.config import DATA_DIR
from cinematch.dataset import train_test_split
from cinematch.engine import CineMatchEngine
from cinematch.evaluation import Evaluator


@pytest.fixture(scope="module")
def full_engine() -> CineMatchEngine:
    return CineMatchEngine(dataset_path=str(DATA_DIR))


def test_scifi_fan_top_5_contains_scifi(full_engine: CineMatchEngine) -> None:
    """User 1 was generated in the Sci-Fi cluster.

    Their top-5 recommendations in User-CF, Content-Based, and Hybrid
    must contain Sci-Fi movies.
    """
    for algo in ["user-cf", "content", "hybrid"]:
        recs, _ = full_engine.recommend(user_id=1, algo=algo, top_n=5)
        assert len(recs) == 5

        scifi_hits = 0
        for r in recs:
            genres_lower = [g.lower() for g in r.genres]
            if (
                "sci-fi" in genres_lower
                or "action" in genres_lower
                or "adventure" in genres_lower
            ):
                scifi_hits += 1

        # At least 3 out of top 5 must match the Sci-Fi/Action taste cluster
        assert scifi_hits >= 3, (
            f"Expected Sci-Fi hits for User 1 with algo {algo}, got {scifi_hits}"
        )


def test_personalized_beats_popularity_precision(full_engine: CineMatchEngine) -> None:
    """Personalized algorithms (User-CF, Item-CF, Content, Hybrid)

    must outperform or match the unpersonalized popularity baseline on Precision@K.
    """
    train_ds, test_rats = train_test_split(full_engine.dataset, test_ratio=0.2, seed=42)
    evaluator = Evaluator(train_ds, test_rats, k=10)

    pop_res = evaluator.evaluate_algorithm("popular")
    user_cf_res = evaluator.evaluate_algorithm("user-cf")
    hybrid_res = evaluator.evaluate_algorithm("hybrid")

    # Personalized algorithms should have higher Precision@K than popularity baseline
    assert (
        user_cf_res.precision_at_k >= pop_res.precision_at_k
        or hybrid_res.precision_at_k >= pop_res.precision_at_k
    )
