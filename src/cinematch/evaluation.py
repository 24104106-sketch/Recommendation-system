"""Evaluation metrics and benchmark runner for CineMatch.

Includes:
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- Precision@K
- Recall@K
- NDCG@K (Normalized Discounted Cumulative Gain at K)
- Catalog Coverage
- Hyperparameter grid search for nearest neighbor algorithms
"""

from __future__ import annotations

import logging
import math
from typing import Any, Literal

from cinematch.collaborative import ItemBasedCF, UserBasedCF
from cinematch.config import RELEVANCE_THRESHOLD
from cinematch.content_based import ContentBasedRecommender
from cinematch.dataset import Dataset, train_test_split
from cinematch.hybrid import HybridRecommender
from cinematch.models import EvaluationResult, Rating
from cinematch.popularity import BayesianPopularityRecommender

logger = logging.getLogger(__name__)


def compute_rmse(actual: list[float], predicted: list[float]) -> float:
    """Compute Root Mean Squared Error.

    Formula:
        RMSE = sqrt( (1 / N) * sum_{i=1}^N (actual_i - predicted_i)^2 )

    Time Complexity:
        O(N).
    """
    if not actual or len(actual) != len(predicted):
        return 0.0
    mse = sum((a - p) ** 2 for a, p in zip(actual, predicted, strict=False)) / len(
        actual
    )
    return math.sqrt(mse)


def compute_mae(actual: list[float], predicted: list[float]) -> float:
    """Compute Mean Absolute Error.

    Formula:
        MAE = (1 / N) * sum_{i=1}^N |actual_i - predicted_i|

    Time Complexity:
        O(N).
    """
    if not actual or len(actual) != len(predicted):
        return 0.0
    return sum(abs(a - p) for a, p in zip(actual, predicted, strict=False)) / len(
        actual
    )


def compute_precision_recall_at_k(
    recommended_ids: list[int],
    relevant_ids: set[int],
    k: int = 10,
) -> tuple[float, float]:
    """Compute Precision@K and Recall@K.

    Formulas:
        Precision@K = |Top_K cap Relevant| / K
        Recall@K = |Top_K cap Relevant| / |Relevant|

    Time Complexity:
        O(K).
    """
    if k <= 0 or not relevant_ids:
        return 0.0, 0.0

    top_k = recommended_ids[:k]
    hits = sum(1 for mid in top_k if mid in relevant_ids)

    precision = hits / float(k)
    recall = hits / float(len(relevant_ids))
    return precision, recall


def compute_ndcg_at_k(
    recommended_ids: list[int],
    test_ratings: dict[int, float],
    k: int = 10,
    threshold: float = RELEVANCE_THRESHOLD,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at K (NDCG@K).

    Formula:
        DCG@K = sum_{i=1}^K (2^{rel_i} - 1) / log_2(i + 1)
        IDCG@K = sum_{i=1}^{min(K, |Rel|)} (2^{rel_ideal_i} - 1) / log_2(i + 1)
        NDCG@K = DCG@K / IDCG@K

    Args:
        recommended_ids: Ordered list of recommended item IDs.
        test_ratings: Actual ratings from test set for this user (item_id -> rating).
        k: Cutoff rank.
        threshold: Minimum rating to consider relevant.

    Returns:
        float: NDCG@K in [0.0, 1.0].
    """
    if k <= 0 or not test_ratings:
        return 0.0

    top_k = recommended_ids[:k]

    dcg = 0.0
    for i, mid in enumerate(top_k):
        rating = test_ratings.get(mid, 0.0)
        # Binary or graded relevance
        rel = 1.0 if rating >= threshold else 0.0
        if rel > 0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(i + 2)

    # Ideal DCG
    actual_relevant_count = sum(1 for r in test_ratings.values() if r >= threshold)
    if actual_relevant_count == 0:
        return 0.0

    ideal_hits = min(k, actual_relevant_count)
    idcg = sum((math.pow(2.0, 1.0) - 1.0) / math.log2(i + 2) for i in range(ideal_hits))

    if idcg == 0.0:
        return 0.0

    return dcg / idcg


class Evaluator:
    """Evaluation harness running offline benchmarks across all algorithms."""

    def __init__(
        self,
        train_dataset: Dataset,
        test_ratings: list[Rating],
        k: int = 10,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
    ) -> None:
        """Initialize Evaluator with train/test split.

        Args:
            train_dataset: Training Dataset instance.
            test_ratings: Ground truth test ratings.
            k: Top-K evaluation cutoff.
            relevance_threshold: Rating threshold for positive relevance.
        """
        self.train_dataset = train_dataset
        self.test_ratings = test_ratings
        self.k = k
        self.threshold = relevance_threshold

        # Group test ratings by user
        self.user_test_ratings: dict[int, dict[int, float]] = {}
        self.user_relevant_items: dict[int, set[int]] = {}

        for r in test_ratings:
            self.user_test_ratings.setdefault(r.user_id, {})[r.movie_id] = r.rating
            if r.rating >= self.threshold:
                self.user_relevant_items.setdefault(r.user_id, set()).add(r.movie_id)

    def evaluate_algorithm(
        self,
        algo_name: Literal["user-cf", "item-cf", "content", "hybrid", "popular"],
        **kwargs: Any,
    ) -> EvaluationResult:
        """Run full evaluation suite for an algorithm.

        Args:
            algo_name: Algorithm to evaluate.
            **kwargs: Extra parameters passed to algorithm constructors.

        Returns:
            EvaluationResult: Computed metrics.
        """
        ds = self.train_dataset

        # Instantiate algorithm
        if algo_name == "user-cf":
            engine: Any = UserBasedCF(
                ds,
                k=kwargs.get("k", 10),
                similarity_metric=kwargs.get("metric", "cosine"),
            )
        elif algo_name == "item-cf":
            engine = ItemBasedCF(ds, k=kwargs.get("k", 10))
        elif algo_name == "content":
            engine = ContentBasedRecommender(ds)
        elif algo_name == "hybrid":
            engine = HybridRecommender(ds, alpha=kwargs.get("alpha", 0.5))
        elif algo_name == "popular":
            engine = BayesianPopularityRecommender(ds)
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")

        # Rating prediction evaluation (RMSE, MAE)
        actuals: list[float] = []
        preds: list[float] = []

        for r in self.test_ratings:
            uid = r.user_id
            mid = r.movie_id
            actuals.append(r.rating)

            if algo_name == "user-cf":
                pred, _ = engine.predict_rating(uid, mid)
            elif algo_name == "item-cf":
                pred, _, _ = engine.predict_rating(uid, mid)
            elif algo_name == "content":
                pred = engine.predict_score(uid, mid)
            elif algo_name == "hybrid":
                pred, _ = engine.predict_score(uid, mid)
            elif algo_name == "popular":
                pred = engine.predict_score(mid)
            else:
                pred = ds.global_mean

            preds.append(pred)

        rmse = compute_rmse(actuals, preds)
        mae = compute_mae(actuals, preds)

        # Ranking evaluation (Precision@K, Recall@K, NDCG@K, Coverage)
        all_recommended_movies: set[int] = set()
        precisions: list[float] = []
        recalls: list[float] = []
        ndcgs: list[float] = []

        evaluated_users = [u for u in self.user_relevant_items if u in ds.user_ratings]

        for uid in evaluated_users:
            relevant = self.user_relevant_items[uid]
            recs = engine.recommend(uid, top_n=self.k, exclude_rated=True)
            rec_ids = [r.movie_id for r in recs]

            all_recommended_movies.update(rec_ids)

            p, rec = compute_precision_recall_at_k(rec_ids, relevant, k=self.k)
            precisions.append(p)
            recalls.append(rec)

            test_u_ratings = self.user_test_ratings.get(uid, {})
            ndcg = compute_ndcg_at_k(
                rec_ids, test_u_ratings, k=self.k, threshold=self.threshold
            )
            ndcgs.append(ndcg)

        mean_precision = sum(precisions) / len(precisions) if precisions else 0.0
        mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
        mean_ndcg = sum(ndcgs) / len(ndcgs) if ndcgs else 0.0

        total_catalog = max(1, len(ds.movies))
        catalog_coverage = len(all_recommended_movies) / float(total_catalog)

        return EvaluationResult(
            algorithm=algo_name,
            rmse=rmse,
            mae=mae,
            precision_at_k=mean_precision,
            recall_at_k=mean_recall,
            ndcg_at_k=mean_ndcg,
            catalog_coverage=catalog_coverage,
            k=self.k,
        )

    def evaluate_all(self) -> list[EvaluationResult]:
        """Run evaluation across all supported algorithms."""
        algorithms: list[
            Literal["user-cf", "item-cf", "content", "hybrid", "popular"]
        ] = [
            "user-cf",
            "item-cf",
            "content",
            "hybrid",
            "popular",
        ]
        return [self.evaluate_algorithm(algo) for algo in algorithms]


def grid_search_cf(
    dataset: Dataset,
    k_values: list[int] | None = None,
    metrics: list[str] | None = None,
    test_ratio: float = 0.2,
) -> dict[str, Any]:
    """Perform grid search hyperparameter tuning for Collaborative Filtering.

    Args:
        dataset: Input dataset.
        k_values: List of k nearest neighbor values to test.
        metrics: List of similarity metrics to test ("cosine", "pearson").
        test_ratio: Fraction for train/test split.

    Returns:
        dict[str, Any]: Best parameters and full parameter results.
    """
    k_vals = k_values or [3, 5, 10, 15, 20]
    metric_vals = metrics or ["cosine", "pearson"]

    train_ds, test_rats = train_test_split(dataset, test_ratio=test_ratio)
    evaluator = Evaluator(train_ds, test_rats)

    results: list[dict[str, Any]] = []
    best_rmse = float("inf")
    best_config: dict[str, Any] = {}

    for k in k_vals:
        for m in metric_vals:
            res = evaluator.evaluate_algorithm("user-cf", k=k, metric=m)
            cfg = {
                "k": k,
                "metric": m,
                "rmse": res.rmse,
                "precision": res.precision_at_k,
            }
            results.append(cfg)
            if res.rmse < best_rmse:
                best_rmse = res.rmse
                best_config = cfg

    return {
        "best_config": best_config,
        "grid_results": results,
    }
