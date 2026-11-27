"""Data models for CineMatch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Movie:
    """Represents a movie in the catalog.

    Attributes:
        movie_id: Unique integer identifier.
        title: Movie title.
        year: Release year or None if unknown.
        genres: List of genre strings.
        description: Brief plot synopsis.
        tags: List of keywords/tags.
    """

    movie_id: int
    title: str
    year: int | None = None
    genres: list[str] = field(default_factory=list)
    description: str = ""
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert movie to dictionary."""
        return {
            "movie_id": self.movie_id,
            "title": self.title,
            "year": self.year,
            "genres": self.genres,
            "description": self.description,
            "tags": self.tags,
        }


@dataclass(frozen=True)
class Rating:
    """Represents a single user rating for a movie.

    Attributes:
        user_id: Unique integer identifier for the user.
        movie_id: Unique integer identifier for the movie.
        rating: Rating value (typically 1.0 to 5.0).
        timestamp: Unix epoch timestamp.
    """

    user_id: int
    movie_id: int
    rating: float
    timestamp: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert rating to dictionary."""
        return {
            "user_id": self.user_id,
            "movie_id": self.movie_id,
            "rating": self.rating,
            "timestamp": self.timestamp,
        }


@dataclass
class User:
    """Represents a user and their ratings profile.

    Attributes:
        user_id: Unique integer identifier.
        ratings: Mapping from movie_id to rating value.
        preferred_genres: Optional list of favorite genres for cold-start onboarding.
    """

    user_id: int
    ratings: dict[int, float] = field(default_factory=dict)
    preferred_genres: list[str] = field(default_factory=list)

    @property
    def mean_rating(self) -> float:
        """Calculate mean rating of this user, or 0.0 if no ratings exist."""
        if not self.ratings:
            return 0.0
        return sum(self.ratings.values()) / len(self.ratings)

    def to_dict(self) -> dict[str, Any]:
        """Convert user to dictionary."""
        return {
            "user_id": self.user_id,
            "ratings": self.ratings,
            "preferred_genres": self.preferred_genres,
            "ratings_count": len(self.ratings),
            "mean_rating": round(self.mean_rating, 2),
        }


@dataclass(frozen=True)
class Recommendation:
    """Represents a scored recommendation result.

    Attributes:
        movie_id: Unique integer identifier for the movie.
        title: Movie title.
        score: Predicted rating or affinity score.
        algorithm: Algorithm identifier that generated this recommendation.
        explanation: Human-readable reason for the recommendation.
        year: Release year or None.
        genres: List of movie genres.
        confidence: Normalized confidence score in [0.0, 1.0].
    """

    movie_id: int
    title: str
    score: float
    algorithm: str
    explanation: str
    year: int | None = None
    genres: list[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Convert recommendation to dictionary."""
        return {
            "movie_id": self.movie_id,
            "title": self.title,
            "year": self.year,
            "genres": self.genres,
            "score": round(self.score, 3),
            "algorithm": self.algorithm,
            "explanation": self.explanation,
            "confidence": round(self.confidence, 3),
        }


@dataclass(frozen=True)
class EvaluationResult:
    """Holds evaluation metrics for a recommendation algorithm.

    Attributes:
        algorithm: Name of algorithm evaluated.
        rmse: Root Mean Squared Error on ratings prediction.
        mae: Mean Absolute Error on ratings prediction.
        precision_at_k: Precision@K ranking metric.
        recall_at_k: Recall@K ranking metric.
        ndcg_at_k: Normalized Discounted Cumulative Gain at K.
        catalog_coverage: Fraction of total catalog recommended across users.
        k: The K cutoff used for top-K metrics.
    """

    algorithm: str
    rmse: float
    mae: float
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    catalog_coverage: float
    k: int

    def to_dict(self) -> dict[str, Any]:
        """Convert evaluation result to dictionary."""
        return {
            "algorithm": self.algorithm,
            "rmse": round(self.rmse, 4),
            "mae": round(self.mae, 4),
            "precision_at_k": round(self.precision_at_k, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "catalog_coverage": round(self.catalog_coverage, 4),
            "k": self.k,
        }
