"""Unified CineMatch recommendation engine facade.

Wraps dataset loading, collaborative filtering, content-based filtering,
hybrid blending, popularity baseline, cold start, and diversity re-ranking
into a single thread-safe facade shared by CLI and Flask web UI.
"""

from __future__ import annotations

import logging
import time

from cinematch.collaborative import ItemBasedCF, UserBasedCF
from cinematch.config import (
    DEFAULT_ALPHA,
    DEFAULT_K,
    DEFAULT_TOP_N,
)
from cinematch.content_based import ContentBasedRecommender
from cinematch.dataset import Dataset, load_dataset, train_test_split
from cinematch.diversity import apply_mmr
from cinematch.evaluation import Evaluator
from cinematch.hybrid import HybridRecommender
from cinematch.models import EvaluationResult, Movie, Rating, Recommendation
from cinematch.popularity import BayesianPopularityRecommender

logger = logging.getLogger(__name__)


class CineMatchEngine:
    """High-level facade for CineMatch recommendation operations."""

    def __init__(
        self,
        dataset: Dataset | None = None,
        dataset_path: str | None = None,
    ) -> None:
        """Initialize the CineMatch recommendation engine.

        Args:
            dataset: Optional pre-loaded Dataset.
            dataset_path: Optional path to dataset directory or movies.csv.
        """
        if dataset is not None:
            self.dataset = dataset
        elif dataset_path is not None:
            self.dataset = load_dataset(dataset_path)
        else:
            from cinematch.config import DATA_DIR

            self.dataset = load_dataset(DATA_DIR)

        # Initialize engines
        self.cb_engine = ContentBasedRecommender(self.dataset)
        self.user_cf = UserBasedCF(self.dataset, k=DEFAULT_K)
        self.item_cf = ItemBasedCF(self.dataset, k=DEFAULT_K)
        self.hybrid = HybridRecommender(self.dataset, alpha=DEFAULT_ALPHA)
        self.popularity = BayesianPopularityRecommender(self.dataset)

        # Pre-build title index
        self._title_to_id: dict[str, int] = {
            m.title.lower(): m.movie_id for m in self.dataset.movies.values()
        }

    def find_movie_by_title(self, query: str) -> Movie | None:
        """Search for a movie by title (exact or case-insensitive substring).

        Args:
            query: Title search query string.

        Returns:
            Movie | None: Matching movie if found.
        """
        q = query.strip().lower()
        if q in self._title_to_id:
            return self.dataset.movies[self._title_to_id[q]]

        # Substring search
        for title_lower, mid in self._title_to_id.items():
            if q in title_lower:
                return self.dataset.movies[mid]

        return None

    def recommend(
        self,
        user_id: int,
        algo: str = "hybrid",
        top_n: int = DEFAULT_TOP_N,
        diversity: float = 1.0,
        genre: str | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
        min_rating: float | None = None,
        exclude_rated: bool = True,
    ) -> tuple[list[Recommendation], float]:
        """Generate recommendations with optional filtering and diversity re-ranking.

        Args:
            user_id: Active user identifier.
            algo: Recommendation algorithm ("user-cf", "item-cf", "content", "hybrid", "popular").
            top_n: Number of recommendations to return.
            diversity: Diversity control (MMR lambda in [0.0, 1.0]).
            genre: Optional genre filter.
            min_year: Optional minimum release year filter.
            max_year: Optional maximum release year filter.
            min_rating: Optional minimum predicted score filter.
            exclude_rated: Whether to exclude already rated movies.

        Returns:
            tuple[list[Recommendation], float]: (recommendations, elapsed_time_seconds)
        """
        start_time = time.perf_counter()

        # Generate a generous candidate pool before filtering and MMR
        pool_size = max(50, top_n * 5)

        if algo == "user-cf":
            candidates = self.user_cf.recommend(
                user_id, top_n=pool_size, exclude_rated=exclude_rated
            )
        elif algo == "item-cf":
            candidates = self.item_cf.recommend(
                user_id, top_n=pool_size, exclude_rated=exclude_rated
            )
        elif algo == "content":
            candidates = self.cb_engine.recommend(
                user_id, top_n=pool_size, exclude_rated=exclude_rated
            )
        elif algo == "popular":
            candidates = self.popularity.recommend(
                user_id=user_id, top_n=pool_size, exclude_rated=exclude_rated
            )
        else:  # default "hybrid"
            candidates = self.hybrid.recommend(
                user_id, top_n=pool_size, exclude_rated=exclude_rated
            )

        # Apply filtering
        filtered: list[Recommendation] = []
        for rec in candidates:
            # Genre filter
            if genre:
                target_g = genre.strip().lower()
                movie_genres_lower = [g.lower() for g in rec.genres]
                if target_g not in movie_genres_lower:
                    continue

            # Year filter
            if min_year is not None and rec.year is not None and rec.year < min_year:
                continue
            if max_year is not None and rec.year is not None and rec.year > max_year:
                continue

            # Min predicted rating filter
            if min_rating is not None and rec.score < min_rating:
                continue

            filtered.append(rec)

        # Apply MMR diversity re-ranking if diversity < 1.0
        if diversity < 0.99:
            final_recs = apply_mmr(
                candidates=filtered,
                cb_engine=self.cb_engine,
                diversity_lambda=diversity,
                top_n=top_n,
            )
        else:
            final_recs = filtered[:top_n]

        elapsed = time.perf_counter() - start_time
        return final_recs, elapsed

    def compare_algorithms(
        self,
        user_id: int,
        top_n: int = 5,
    ) -> dict[str, list[Recommendation]]:
        """Generate side-by-side recommendations across all algorithms for a user.

        Args:
            user_id: Active user identifier.
            top_n: Number of recommendations per algorithm.

        Returns:
            dict[str, list[Recommendation]]: Algorithm name -> recommendation list.
        """
        algos = ["user-cf", "item-cf", "content", "hybrid", "popular"]
        results: dict[str, list[Recommendation]] = {}

        for algo in algos:
            recs, _ = self.recommend(
                user_id=user_id, algo=algo, top_n=top_n, diversity=1.0
            )
            results[algo] = recs

        return results

    def add_user_rating(self, user_id: int, movie_id: int, rating_val: float) -> Rating:
        """Add or update a user rating dynamically and refresh indices.

        Args:
            user_id: User identifier.
            movie_id: Movie identifier.
            rating_val: Rating in [1.0, 5.0].

        Returns:
            Rating: The newly recorded rating.
        """
        rating_val = max(1.0, min(5.0, float(rating_val)))
        new_rating = Rating(
            user_id=user_id,
            movie_id=movie_id,
            rating=rating_val,
            timestamp=int(time.time()),
        )

        # Update in-memory dataset
        self.dataset.ratings.append(new_rating)
        self.dataset.user_ratings.setdefault(user_id, {})[movie_id] = rating_val
        self.dataset.movie_ratings.setdefault(movie_id, {})[user_id] = rating_val

        # Recalculate means
        u_rats = self.dataset.user_ratings[user_id]
        self.dataset.user_means[user_id] = sum(u_rats.values()) / len(u_rats)

        m_rats = self.dataset.movie_ratings[movie_id]
        self.dataset.movie_means[movie_id] = sum(m_rats.values()) / len(m_rats)

        # Invalidate CF user similarity cache for this user
        keys_to_del = [k for k in self.user_cf._user_sim_cache if user_id in k]
        for k in keys_to_del:
            del self.user_cf._user_sim_cache[k]

        return new_rating

    def run_evaluation(self, k: int = 10) -> list[EvaluationResult]:
        """Run full evaluation on the dataset with train/test split.

        Args:
            k: Evaluation cutoff K.

        Returns:
            list[EvaluationResult]: Evaluation metrics for all algorithms.
        """
        train_ds, test_rats = train_test_split(self.dataset, test_ratio=0.2)
        evaluator = Evaluator(train_ds, test_rats, k=k)
        return evaluator.evaluate_all()
