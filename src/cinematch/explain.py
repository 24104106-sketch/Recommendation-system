"""Explanation generation utilities for CineMatch recommendations."""

from __future__ import annotations

from cinematch.models import Movie


def format_explanation(
    movie: Movie,
    algorithm: str,
    score: float,
    context: dict | None = None,
) -> str:
    """Generate a clean, informative user-facing explanation for a recommendation.

    Args:
        movie: The recommended Movie.
        algorithm: Algorithm code ("user-cf", "item-cf", "content", "hybrid", "popular").
        score: Predicted rating score.
        context: Optional dictionary containing additional contextual information
                 (e.g., neighbor user IDs, source movie, matched genres).

    Returns:
        str: Human-readable explanation string.
    """
    context = context or {}

    if algorithm == "user-cf":
        neighbors = context.get("neighbors", [])
        if neighbors:
            users_str = ", ".join(f"User {u}" for u in neighbors[:2])
            return f"Liked by viewers with similar tastes ({users_str})"
        return "Popular among users with taste profiles similar to yours"

    elif algorithm == "item-cf":
        source_title = context.get("source_title")
        source_rating = context.get("source_rating")
        if source_title and source_rating:
            return f"Because you rated '{source_title}' {source_rating:.1f}★"
        elif source_title:
            return f"Because you enjoyed '{source_title}'"
        return "Frequently watched alongside movies you loved"

    elif algorithm in ("content", "content-similar"):
        genres = context.get("genres", movie.genres[:2])
        genres_str = ", ".join(genres)
        source_title = context.get("source_title")
        if source_title:
            return f"Shares themes and {genres_str} style with '{source_title}'"
        return f"Shares your preferred genres: {genres_str}"

    elif algorithm == "hybrid":
        summary_val = context.get("summary")
        if isinstance(summary_val, str):
            return summary_val
        return f"Combines your genre preferences and collaborative recommendations ({score:.1f}★)"

    elif algorithm == "popular":
        rating_count = context.get("rating_count")
        if rating_count:
            return f"One of our highest-rated films ({rating_count} community reviews)"
        return "Highly rated community favorite"

    return f"Recommended match score: {score:.1f}★"
