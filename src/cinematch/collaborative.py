"""Collaborative filtering algorithms implemented from scratch.

Includes:
1. User-based Collaborative Filtering (UserCF)
2. Item-based Collaborative Filtering (ItemCF)
"""

from __future__ import annotations

import logging
from typing import Literal

from cinematch.config import (
    DEFAULT_K,
    MAX_RATING,
    MIN_RATING,
)
from cinematch.dataset import Dataset
from cinematch.models import Recommendation
from cinematch.similarity import (
    adjusted_cosine_similarity,
    cosine_similarity,
    pearson_correlation,
)

logger = logging.getLogger(__name__)


class UserBasedCF:
    """User-Based Collaborative Filtering.

    Predicts a user's rating for an item using the weighted average of ratings
    given by the user's k nearest neighbors, adjusted for user rating biases
    (mean-centering).

    Mathematical Formula:
        r_hat_{u, i} = r_bar_u +
            (sum_{v in N_k(u; i)} sim(u, v) * (r_{v, i} - r_bar_v)) /
            (sum_{v in N_k(u; i)} |sim(u, v)|)

        where:
        - N_k(u; i) is the set of top-k neighbours of u who rated item i with sim(u, v) > 0.
        - r_bar_u is user u's average rating.
        - r_bar_v is neighbour v's average rating.

    Time Complexity:
        - Precomputing user similarities on demand: O(|U| * |I_avg|).
        - Predicting rating for one item: O(k).
        - Recommending top-N across catalog: O(|I_unseen| * k + |I_unseen| log N).
    """

    def __init__(
        self,
        dataset: Dataset,
        k: int = DEFAULT_K,
        similarity_metric: Literal["cosine", "pearson"] = "cosine",
    ) -> None:
        """Initialize UserBasedCF.

        Args:
            dataset: CineMatch dataset instance.
            k: Number of nearest neighbors to consider.
            similarity_metric: Metric to measure user-user similarity ("cosine" or "pearson").
        """
        self.dataset = dataset
        self.k = k
        self.metric = similarity_metric
        # Cache for user similarity: (u1, u2) -> similarity
        self._user_sim_cache: dict[tuple[int, int], float] = {}

    def get_user_similarity(self, u1: int, u2: int) -> float:
        """Calculate or retrieve similarity between two users.

        Args:
            u1: First user ID.
            u2: Second user ID.

        Returns:
            float: Similarity value in [-1.0, 1.0].
        """
        if u1 == u2:
            return 1.0

        pair = (min(u1, u2), max(u1, u2))
        if pair in self._user_sim_cache:
            return self._user_sim_cache[pair]

        r1 = self.dataset.user_ratings.get(u1, {})
        r2 = self.dataset.user_ratings.get(u2, {})

        if self.metric == "pearson":
            sim = pearson_correlation(r1, r2, min_common=1)
        else:
            sim = cosine_similarity(r1, r2)

        self._user_sim_cache[pair] = sim
        return sim

    def predict_rating(
        self,
        user_id: int,
        movie_id: int,
    ) -> tuple[float, list[int]]:
        """Predict rating for user on a specific movie.

        Args:
            user_id: User identifier.
            movie_id: Movie identifier.

        Returns:
            tuple[float, list[int]]: (predicted_rating, list_of_contributing_neighbor_ids)
        """
        # User baseline
        u_mean = self.dataset.user_means.get(user_id, self.dataset.global_mean)

        # Users who rated this movie
        raters = self.dataset.movie_ratings.get(movie_id, {})
        if not raters:
            m_mean = self.dataset.movie_means.get(movie_id, self.dataset.global_mean)
            return m_mean, []

        # Find similarities with raters
        sim_raters: list[tuple[float, int]] = []
        for other_u in raters:
            if other_u == user_id:
                continue
            sim = self.get_user_similarity(user_id, other_u)
            if sim > 0.0:  # Only positive correlations contribute
                sim_raters.append((sim, other_u))

        if not sim_raters:
            return u_mean, []

        # Take top-k most similar neighbors
        sim_raters.sort(key=lambda x: -x[0])
        top_neighbors = sim_raters[: self.k]

        numerator = 0.0
        denominator = 0.0
        contributing_users: list[int] = []

        for sim, other_u in top_neighbors:
            other_mean = self.dataset.user_means.get(other_u, self.dataset.global_mean)
            rating = raters[other_u]
            numerator += sim * (rating - other_mean)
            denominator += abs(sim)
            contributing_users.append(other_u)

        if denominator == 0.0:
            pred = u_mean
        else:
            pred = u_mean + (numerator / denominator)

        clamped_pred = max(MIN_RATING, min(MAX_RATING, pred))
        return clamped_pred, contributing_users

    def recommend(
        self,
        user_id: int,
        top_n: int = 10,
        exclude_rated: bool = True,
    ) -> list[Recommendation]:
        """Recommend top-N unseen movies for the given user.

        Args:
            user_id: Target user ID.
            top_n: Maximum recommendations to return.
            exclude_rated: Whether to exclude already rated movies.

        Returns:
            list[Recommendation]: Ranked list of recommendations.
        """
        user_rats = self.dataset.user_ratings.get(user_id, {})
        already_rated = set(user_rats.keys()) if exclude_rated else set()

        candidates: list[tuple[float, int, list[int]]] = []
        for mid in self.dataset.movies:
            if mid in already_rated:
                continue
            pred_score, neighbors = self.predict_rating(user_id, mid)
            candidates.append((pred_score, mid, neighbors))

        # Sort descending by predicted score, tie-break by movie_id ascending
        candidates.sort(key=lambda x: (-x[0], x[1]))

        recommendations: list[Recommendation] = []
        for score, mid, neighbors in candidates[:top_n]:
            movie = self.dataset.movies[mid]
            if neighbors:
                sample_neighbors = ", ".join(f"User {u}" for u in neighbors[:2])
                explanation = (
                    f"Liked by viewers with similar tastes ({sample_neighbors})"
                )
                conf = min(1.0, len(neighbors) / float(self.k))
            else:
                explanation = "Recommended based on community popularity"
                conf = 0.5

            recommendations.append(
                Recommendation(
                    movie_id=mid,
                    title=movie.title,
                    score=score,
                    algorithm="user-cf",
                    explanation=explanation,
                    year=movie.year,
                    genres=movie.genres,
                    confidence=conf,
                )
            )

        return recommendations


class ItemBasedCF:
    """Item-Based Collaborative Filtering.

    Predicts ratings based on the similarity between items that the active user
    has already rated and the candidate target item.

    Mathematical Formula:
        r_hat_{u, i} = (sum_{j in R(u) cap N_k(i)} sim(i, j) * r_{u, j}) /
                       (sum_{j in R(u) cap N_k(i)} |sim(i, j)|)

        where:
        - sim(i, j) is calculated using adjusted cosine similarity
        - N_k(i) are the k items most similar to item i
        - R(u) are the items rated by user u.

    Time Complexity:
        - Item similarity: O(|U_ij|).
        - Rating prediction: O(k).
        - Recommendation ranking: O(|I_unseen| * |R_u|).
    """

    def __init__(
        self,
        dataset: Dataset,
        k: int = DEFAULT_K,
        similarity_metric: Literal["adjusted_cosine", "cosine"] = "adjusted_cosine",
    ) -> None:
        """Initialize ItemBasedCF.

        Args:
            dataset: CineMatch dataset instance.
            k: Maximum similar items to consider per target.
            similarity_metric: Similarity calculation ("adjusted_cosine" or "cosine").
        """
        self.dataset = dataset
        self.k = k
        self.metric = similarity_metric
        self._item_sim_cache: dict[tuple[int, int], float] = {}

    def get_item_similarity(self, m1: int, m2: int) -> float:
        """Calculate or retrieve similarity between two items.

        Args:
            m1: First movie ID.
            m2: Second movie ID.

        Returns:
            float: Similarity value in [-1.0, 1.0].
        """
        if m1 == m2:
            return 1.0

        pair = (min(m1, m2), max(m1, m2))
        if pair in self._item_sim_cache:
            return self._item_sim_cache[pair]

        r1 = self.dataset.movie_ratings.get(m1, {})
        r2 = self.dataset.movie_ratings.get(m2, {})

        if self.metric == "adjusted_cosine":
            sim = adjusted_cosine_similarity(
                r1, r2, self.dataset.user_means, min_common=1
            )
        else:
            sim = cosine_similarity(r1, r2)

        self._item_sim_cache[pair] = sim
        return sim

    def predict_rating(
        self,
        user_id: int,
        movie_id: int,
    ) -> tuple[float, int | None, float]:
        """Predict user rating for a movie using item similarity.

        Args:
            user_id: User identifier.
            movie_id: Movie identifier.

        Returns:
            tuple[float, int | None, float]: (predicted_score, most_influential_movie_id, similarity)
        """
        user_rats = self.dataset.user_ratings.get(user_id, {})
        u_mean = self.dataset.user_means.get(user_id, self.dataset.global_mean)

        if not user_rats:
            return u_mean, None, 0.0

        scored_neighbors: list[tuple[float, int, float]] = []
        for rated_mid, rating in user_rats.items():
            if rated_mid == movie_id:
                continue
            sim = self.get_item_similarity(movie_id, rated_mid)
            if sim > 0.0:
                scored_neighbors.append((sim, rated_mid, rating))

        if not scored_neighbors:
            return u_mean, None, 0.0

        # Sort by similarity descending
        scored_neighbors.sort(key=lambda x: -x[0])
        top_k = scored_neighbors[: self.k]

        numerator = 0.0
        denominator = 0.0
        best_mid: int | None = None
        best_sim = 0.0

        for sim, rated_mid, rating in top_k:
            numerator += sim * rating
            denominator += abs(sim)
            if best_mid is None:
                best_mid = rated_mid
                best_sim = sim

        if denominator == 0.0:
            pred = u_mean
        else:
            pred = numerator / denominator

        clamped_pred = max(MIN_RATING, min(MAX_RATING, pred))
        return clamped_pred, best_mid, best_sim

    def recommend(
        self,
        user_id: int,
        top_n: int = 10,
        exclude_rated: bool = True,
    ) -> list[Recommendation]:
        """Recommend top-N unseen movies for the given user.

        Args:
            user_id: Target user ID.
            top_n: Number of recommendations to return.
            exclude_rated: Whether to exclude rated items.

        Returns:
            list[Recommendation]: Ranked list of recommendations.
        """
        user_rats = self.dataset.user_ratings.get(user_id, {})
        already_rated = set(user_rats.keys()) if exclude_rated else set()

        candidates: list[tuple[float, int, int | None, float]] = []
        for mid in self.dataset.movies:
            if mid in already_rated:
                continue
            pred_score, best_mid, best_sim = self.predict_rating(user_id, mid)
            candidates.append((pred_score, mid, best_mid, best_sim))

        # Sort descending by score, tie-break by movie_id ascending
        candidates.sort(key=lambda x: (-x[0], x[1]))

        results: list[Recommendation] = []
        for score, mid, best_mid, best_sim in candidates[:top_n]:
            movie = self.dataset.movies[mid]
            if best_mid and best_mid in self.dataset.movies:
                rated_title = self.dataset.movies[best_mid].title
                rated_val = user_rats.get(best_mid, 5.0)
                explanation = f"Because you rated '{rated_title}' {rated_val:.1f}★"
                conf = min(1.0, max(0.2, best_sim))
            else:
                explanation = "Matches patterns of movies you have enjoyed"
                conf = 0.5

            results.append(
                Recommendation(
                    movie_id=mid,
                    title=movie.title,
                    score=score,
                    algorithm="item-cf",
                    explanation=explanation,
                    year=movie.year,
                    genres=movie.genres,
                    confidence=conf,
                )
            )

        return results
