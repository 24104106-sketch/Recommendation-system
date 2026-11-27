"""Hybrid recommendation system blending collaborative and content-based filtering.

Uses a configurable alpha weight with graceful fallback for cold-start users
and unrated items.
"""

from __future__ import annotations

from cinematch.collaborative import ItemBasedCF, UserBasedCF
from cinematch.config import DEFAULT_ALPHA, DEFAULT_K
from cinematch.content_based import ContentBasedRecommender
from cinematch.dataset import Dataset
from cinematch.models import Recommendation
from cinematch.popularity import BayesianPopularityRecommender


class HybridRecommender:
    """Weighted Hybrid Recommender.

    Blends predicted scores from Collaborative Filtering (User-CF or Item-CF)
    and Content-Based Filtering using linear weighting:

    Formula:
        Score(u, i) = alpha * Score_CF(u, i) + (1 - alpha) * Score_CB(u, i)

        where:
        - alpha in [0.0, 1.0] controls the balance
        - Score_CF is from UserBasedCF or ItemBasedCF (scale 1.0 - 5.0)
        - Score_CB is from ContentBasedRecommender (scaled to 1.0 - 5.0)

    Graceful Fallback Logic:
        - If user has no CF history (cold user): fallback 100% to Content-Based or Popularity.
        - If candidate item has no ratings: fallback 100% to Content-Based.
        - If both have zero signal: fallback to Bayesian Popularity baseline.

    Time Complexity:
        O(CF_predict + CB_predict) per candidate movie.
    """

    def __init__(
        self,
        dataset: Dataset,
        alpha: float = DEFAULT_ALPHA,
        cf_variant: str = "user-cf",
        k: int = DEFAULT_K,
    ) -> None:
        """Initialize hybrid recommender.

        Args:
            dataset: CineMatch dataset instance.
            alpha: Weight for collaborative filtering in [0.0, 1.0].
            cf_variant: "user-cf" or "item-cf".
            k: Nearest neighbors hyperparameter for CF.
        """
        self.dataset = dataset
        self.alpha = max(0.0, min(1.0, alpha))
        self.cf_variant = cf_variant

        if cf_variant == "item-cf":
            self.cf_engine: UserBasedCF | ItemBasedCF = ItemBasedCF(dataset, k=k)
        else:
            self.cf_engine = UserBasedCF(dataset, k=k)

        self.cb_engine = ContentBasedRecommender(dataset)
        self.pop_engine = BayesianPopularityRecommender(dataset)

    def predict_score(self, user_id: int, movie_id: int) -> tuple[float, str]:
        """Predict blended score for user on a candidate movie.

        Args:
            user_id: User identifier.
            movie_id: Movie identifier.

        Returns:
            tuple[float, str]: (blended_score, explanation_details)
        """
        u_ratings = self.dataset.user_ratings.get(user_id, {})
        has_user_cf = len(u_ratings) > 0
        has_item_cf = movie_id in self.dataset.movie_ratings

        # CF score
        cf_score: float | None = None
        if has_user_cf and has_item_cf:
            if isinstance(self.cf_engine, UserBasedCF):
                cf_score, _ = self.cf_engine.predict_rating(user_id, movie_id)
            else:
                cf_score, _, _ = self.cf_engine.predict_rating(user_id, movie_id)

        # CB score
        cb_score: float | None = None
        if has_user_cf and movie_id in self.cb_engine.movie_vectors:
            cb_score = self.cb_engine.predict_score(user_id, movie_id)

        # Blending logic with fallbacks
        if cf_score is not None and cb_score is not None:
            blended = (self.alpha * cf_score) + ((1.0 - self.alpha) * cb_score)
            explanation = (
                f"Blended: {int(self.alpha * 100)}% similar viewers ({cf_score:.1f}★) + "
                f"{int((1 - self.alpha) * 100)}% content match ({cb_score:.1f}★)"
            )
            return blended, explanation
        elif cf_score is not None:
            return cf_score, f"Community-driven rating match ({cf_score:.1f}★)"
        elif cb_score is not None:
            return cb_score, f"Content-driven preference match ({cb_score:.1f}★)"
        else:
            pop_score = self.pop_engine.predict_score(movie_id)
            return pop_score, f"Community baseline rating ({pop_score:.1f}★)"

    def recommend(
        self,
        user_id: int,
        top_n: int = 10,
        exclude_rated: bool = True,
    ) -> list[Recommendation]:
        """Recommend top-N items using weighted hybrid logic.

        Args:
            user_id: Target user ID.
            top_n: Number of recommendations to return.
            exclude_rated: Whether to filter out already rated movies.

        Returns:
            list[Recommendation]: Ranked list of recommendations.
        """
        user_rats = self.dataset.user_ratings.get(user_id, {})
        already_rated = set(user_rats.keys()) if exclude_rated else set()

        candidates: list[tuple[float, int, str]] = []
        for mid in self.dataset.movies:
            if mid in already_rated:
                continue
            score, explanation = self.predict_score(user_id, mid)
            candidates.append((score, mid, explanation))

        # Sort descending by score, tie-break by movie_id ascending
        candidates.sort(key=lambda x: (-x[0], x[1]))

        results: list[Recommendation] = []
        for score, mid, explanation in candidates[:top_n]:
            movie = self.dataset.movies[mid]
            results.append(
                Recommendation(
                    movie_id=mid,
                    title=movie.title,
                    score=score,
                    algorithm="hybrid",
                    explanation=explanation,
                    year=movie.year,
                    genres=movie.genres,
                    confidence=0.85,
                )
            )

        return results
