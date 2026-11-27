"""Tests for explanation generation and formatting."""

from __future__ import annotations

from cinematch.explain import format_explanation
from cinematch.models import Movie


def test_format_explanation_variants() -> None:
    m = Movie(1, "Inception", genres=["Action", "Sci-Fi"])

    # User-CF
    exp_user = format_explanation(m, "user-cf", 4.5, {"neighbors": [2, 3]})
    assert "User 2" in exp_user

    # Item-CF
    exp_item = format_explanation(
        m, "item-cf", 4.8, {"source_title": "Matrix", "source_rating": 5.0}
    )
    assert "Matrix" in exp_item
    assert "5.0★" in exp_item

    # Content
    exp_cb = format_explanation(m, "content", 4.2, {"genres": ["Action", "Sci-Fi"]})
    assert "Action" in exp_cb

    # Popular
    exp_pop = format_explanation(m, "popular", 4.4, {"rating_count": 25})
    assert "25" in exp_pop
