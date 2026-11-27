"""Tests for similarity metrics."""

from __future__ import annotations

import math

from cinematch.similarity import (
    adjusted_cosine_similarity,
    cosine_similarity,
    jaccard_similarity,
    pearson_correlation,
)


def test_cosine_similarity_identical() -> None:
    v1 = {"a": 1.0, "b": 2.0, "c": 3.0}
    assert math.isclose(cosine_similarity(v1, v1), 1.0, rel_tol=1e-5)


def test_cosine_similarity_orthogonal() -> None:
    v1 = {"a": 1.0, "b": 2.0}
    v2 = {"c": 3.0, "d": 4.0}
    assert cosine_similarity(v1, v2) == 0.0


def test_cosine_similarity_zero_vector() -> None:
    v1 = {"a": 0.0, "b": 0.0}
    v2 = {"a": 1.0, "b": 2.0}
    assert cosine_similarity(v1, v2) == 0.0
    assert cosine_similarity({}, v2) == 0.0
    assert cosine_similarity(v1, {}) == 0.0


def test_cosine_similarity_known_values() -> None:
    # v1 = (3, 4), v2 = (4, 3)
    # dot = 12 + 12 = 24, norms = 5 * 5 = 25 -> 24/25 = 0.96
    v1 = {1: 3.0, 2: 4.0}
    v2 = {1: 4.0, 2: 3.0}
    assert math.isclose(cosine_similarity(v1, v2), 0.96, rel_tol=1e-5)


def test_pearson_correlation_perfect() -> None:
    r1 = {1: 1.0, 2: 2.0, 3: 3.0}
    r2 = {1: 2.0, 2: 4.0, 3: 6.0}
    assert math.isclose(pearson_correlation(r1, r2), 1.0, rel_tol=1e-5)


def test_pearson_correlation_negative() -> None:
    r1 = {1: 1.0, 2: 2.0, 3: 3.0}
    r2 = {1: 5.0, 2: 3.0, 3: 1.0}
    assert math.isclose(pearson_correlation(r1, r2), -1.0, rel_tol=1e-5)


def test_pearson_correlation_zero_variance() -> None:
    # Constant ratings have zero variance
    r1 = {1: 3.0, 2: 3.0, 3: 3.0}
    r2 = {1: 1.0, 2: 2.0, 3: 4.0}
    assert pearson_correlation(r1, r2) == 0.0


def test_pearson_correlation_insufficient_common() -> None:
    r1 = {1: 3.0, 2: 4.0}
    r2 = {3: 4.0, 4: 5.0}
    assert pearson_correlation(r1, r2, min_common=1) == 0.0
    assert pearson_correlation(r1, {1: 4.0}, min_common=2) == 0.0
    assert pearson_correlation({}, {}) == 0.0


def test_jaccard_similarity() -> None:
    s1 = {"action", "sci-fi", "thriller"}
    s2 = {"action", "drama"}
    # intersection: action (1), union: action, sci-fi, thriller, drama (4) -> 0.25
    assert jaccard_similarity(s1, s2) == 0.25
    assert jaccard_similarity(set(), set()) == 0.0
    assert jaccard_similarity(["a", "b"], ["b", "c"]) == 1.0 / 3.0


def test_adjusted_cosine_similarity() -> None:
    # Item 1 rated by user 1 (5.0) and user 2 (3.0)
    # Item 2 rated by user 1 (4.0) and user 2 (2.0)
    # User means: user 1 = 4.0, user 2 = 2.0
    # diff item 1: u1 = 5-4 = +1, u2 = 3-2 = +1
    # diff item 2: u1 = 4-4 = 0, u2 = 2-2 = 0 -> denom is 0 -> 0.0
    item1 = {1: 5.0, 2: 3.0}
    item2 = {1: 4.0, 2: 2.0}
    user_means = {1: 4.0, 2: 2.0}
    assert adjusted_cosine_similarity(item1, item2, user_means) == 0.0

    # Non-zero case:
    # item1: u1: 5 (mean 3, diff +2), u2: 1 (mean 3, diff -2)
    # item2: u1: 4 (mean 3, diff +1), u2: 2 (mean 3, diff -1)
    # numerator: (+2)*(+1) + (-2)*(-1) = 2 + 2 = 4
    # var1: 4 + 4 = 8, var2: 1 + 1 = 2 -> sqrt(16) = 4 -> 4/4 = 1.0
    item1 = {1: 5.0, 2: 1.0}
    item2 = {1: 4.0, 2: 2.0}
    user_means = {1: 3.0, 2: 3.0}
    assert math.isclose(
        adjusted_cosine_similarity(item1, item2, user_means), 1.0, rel_tol=1e-5
    )
    assert adjusted_cosine_similarity({}, item2, user_means) == 0.0
    assert adjusted_cosine_similarity(item1, {3: 4.0}, user_means, min_common=1) == 0.0
