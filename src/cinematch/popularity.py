"""Popularity and Bayesian weighted rating baseline recommender.

Implements the IMDB-style Bayesian formula to rank items balancing
average rating with the number of reviews.
"""

from __future__ import annotations

from cinematch.config import BAYESIAN_M
from cinematch.dataset import Dataset
from cinematch.models import Recommendation


class BayesianPopularityRecommender:
    """Bayesian Weighted Rating Recommender.

    Calculates an adjusted average rating that pulls items with few ratings
    toward the global mean, avoiding the problem of items with 1 review of 5.0
    artificially topping the charts.

    Formula:
        WR = (v / (v + m)) * R + (m / (v + m)) * C

        where:
        - v is the number of ratings for the movie
        - m is the minimum ratings threshold (prior weight)
        - R is the average rating for the movie
        - C is the mean rating across the entire dataset

    Time Complexity:
        - Precomputing scores: O(M) where M is the number of movies.
        - Recommending top-N: O(M log N).
    """

    def __init__(self, dataset: Dataset, m: int = BAYESIAN_M) -> None:
        """Initialize Bayesian recommender.

        Args:
            dataset: CineMatch dataset instance.
            m: Minimum vote weight threshold.
        """
        self.dataset = dataset
        self.m = m
        self.scores: dict[int, float] = {}
        self._compute_scores()

    def _compute_scores(self) -> None:
        """Compute the Bayesian weighted rating for each movie."""
        c = self.dataset.global_mean

        for mid in self.dataset.movies:
            ratings = self.dataset.movie_ratings.get(mid, {})
            v = len(ratings)
            if v > 0:
                r = sum(ratings.values()) / v
                wr = (v / (v + self.m)) * r + (self.m / (v + self.m)) * c
            else:
                wr = c
            self.scores[mid] = wr

    def predict_score(self, movie_id: int) -> float:
        """Get the Bayesian score for a given movie."""
        return self.scores.get(movie_id, self.dataset.global_mean)

    def recommend(
        self,
        user_id: int | None = None,
        top_n: int = 10,
        exclude_rated: bool = True,
    ) -> list[Recommendation]:
        """Recommend top-N popular movies, optionally filtering out user-rated movies.

        Args:
            user_id: Target user ID, or None for general popular movies.
            top_n: Number of recommendations to return.
            exclude_rated: Whether to filter out movies already rated by user.

        Returns:
            list[Recommendation]: Ranked list of recommendations.
        """
        already_rated: set[int] = set()
        if user_id is not None and exclude_rated:
            already_rated = set(self.dataset.user_ratings.get(user_id, {}).keys())

        candidates: list[tuple[float, int]] = []
        for mid, score in self.scores.items():
            if mid in already_rated:
                continue
            candidates.append((score, mid))

        # Sort descending by score, tie-break by movie_id ascending
        candidates.sort(key=lambda x: (-x[0], x[1]))

        results: list[Recommendation] = []
        for score, mid in candidates[:top_n]:
            movie = self.dataset.movies[mid]
            v = len(self.dataset.movie_ratings.get(mid, {}))
            avg_r = self.dataset.movie_means.get(mid, self.dataset.global_mean)
            explanation = f"Community favorite with {v} ratings (avg {avg_r:.1f}★, weighted score {score:.2f})"

            results.append(
                Recommendation(
                    movie_id=mid,
                    title=movie.title,
                    score=score,
                    algorithm="popular",
                    explanation=explanation,
                    year=movie.year,
                    genres=movie.genres,
                    confidence=min(1.0, v / 20.0),
                )
            )

        return results
