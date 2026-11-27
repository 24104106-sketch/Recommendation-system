"""Tests for storage and persistence utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cinematch.models import Recommendation, User
from cinematch.storage import (
    export_recommendations_csv,
    export_recommendations_json,
    load_user_profile,
    save_user_profile,
)


def test_save_and_load_user_profile(tmp_path: Path) -> None:
    user = User(
        user_id=101,
        ratings={1: 5.0, 2: 3.5},
        preferred_genres=["Sci-Fi", "Action"],
    )
    profile_path = tmp_path / "user_101.json"
    saved_path = save_user_profile(user, output_path=profile_path)
    assert saved_path.is_file()

    loaded = load_user_profile(profile_path)
    assert loaded.user_id == 101
    assert loaded.ratings[1] == 5.0
    assert loaded.ratings[2] == 3.5
    assert loaded.preferred_genres == ["Sci-Fi", "Action"]
    assert loaded.mean_rating == (5.0 + 3.5) / 2.0


def test_load_user_profile_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_user_profile(tmp_path / "non_existent.json")


def test_export_recommendations_json_and_csv(tmp_path: Path) -> None:
    recs = [
        Recommendation(
            movie_id=1,
            title="Inception",
            score=4.8,
            algorithm="hybrid",
            explanation="Great match",
            year=2010,
            genres=["Action", "Sci-Fi"],
            confidence=0.9,
        )
    ]
    json_path = tmp_path / "recs.json"
    csv_path = tmp_path / "recs.csv"

    export_recommendations_json(recs, json_path)
    assert json_path.is_file()
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
        assert len(data) == 1
        assert data[0]["title"] == "Inception"

    export_recommendations_csv(recs, csv_path)
    assert csv_path.is_file()
    content = csv_path.read_text(encoding="utf-8")
    assert "Inception" in content
