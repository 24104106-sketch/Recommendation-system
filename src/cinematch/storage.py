"""Storage and persistence utilities for CineMatch.

Manages saving and loading new user profiles and ratings to JSON,
as well as exporting recommendations to CSV or JSON formats.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from cinematch.config import DATA_DIR
from cinematch.models import Recommendation, User

logger = logging.getLogger(__name__)


def save_user_profile(user: User, output_path: Path | str | None = None) -> Path:
    """Save a user profile to a JSON file.

    Args:
        user: The User instance to save.
        output_path: Optional path for the JSON file. Defaults to data/user_{id}.json.

    Returns:
        Path: Path to the saved file.
    """
    if output_path is None:
        target_path = DATA_DIR / f"user_{user.user_id}.json"
    else:
        target_path = Path(output_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(user.to_dict(), f, indent=2)

    return target_path


def load_user_profile(profile_path: Path | str) -> User:
    """Load a User profile from a JSON file.

    Args:
        profile_path: Path to the profile JSON file.

    Returns:
        User: Loaded User instance.
    """
    path = Path(profile_path)
    if not path.is_file():
        raise FileNotFoundError(f"User profile not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    ratings = {int(k): float(v) for k, v in data.get("ratings", {}).items()}
    return User(
        user_id=int(data["user_id"]),
        ratings=ratings,
        preferred_genres=data.get("preferred_genres", []),
    )


def export_recommendations_csv(
    recommendations: Sequence[Recommendation],
    output_path: Path | str,
) -> Path:
    """Export recommendations to a CSV file.

    Args:
        recommendations: Sequence of Recommendation objects.
        output_path: Destination file path.

    Returns:
        Path: The written file path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rank",
                "movieId",
                "title",
                "year",
                "genres",
                "score",
                "algorithm",
                "explanation",
            ]
        )
        for idx, rec in enumerate(recommendations, start=1):
            writer.writerow(
                [
                    idx,
                    rec.movie_id,
                    rec.title,
                    rec.year or "",
                    "|".join(rec.genres),
                    f"{rec.score:.2f}",
                    rec.algorithm,
                    rec.explanation,
                ]
            )

    return path


def export_recommendations_json(
    recommendations: Sequence[Recommendation],
    output_path: Path | str,
) -> Path:
    """Export recommendations to a JSON file.

    Args:
        recommendations: Sequence of Recommendation objects.
        output_path: Destination file path.

    Returns:
        Path: The written file path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = [rec.to_dict() for rec in recommendations]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return path
