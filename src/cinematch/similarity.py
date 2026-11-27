"""Similarity metrics implemented from scratch using the Python standard library.

Includes:
- Cosine similarity
- Pearson correlation coefficient
- Jaccard similarity
- Adjusted cosine similarity

Each function handles edge cases including zero-variance, division-by-zero,
and disjoint item sets.
"""

from __future__ import annotations

import math
from collections.abc import Hashable
from typing import Any, TypeVar

K = TypeVar("K", bound=Hashable)


def cosine_similarity(
    vec1: dict[K, float],
    vec2: dict[K, float],
) -> float:
    """Compute cosine similarity between two sparse numerical vectors.

    Formula:
        cos(u, v) = (u . v) / (||u|| * ||v||)
                  = sum_{i in common} (u_i * v_i) / (sqrt(sum u_i^2) * sqrt(sum v_i^2))

    Time Complexity:
        O(|vec1| + |vec2|) to compute norms and intersection dot product.

    Args:
        vec1: First vector as key -> value mapping.
        vec2: Second vector as key -> value mapping.

    Returns:
        float: Cosine similarity in range [-1.0, 1.0], or 0.0 if either norm is zero.
    """
    if not vec1 or not vec2:
        return 0.0

    # Determine smaller vector to optimize common keys iteration
    if len(vec1) > len(vec2):
        smaller, larger = vec2, vec1
    else:
        smaller, larger = vec1, vec2

    dot_product = 0.0
    for key, val in smaller.items():
        if key in larger:
            dot_product += val * larger[key]

    if dot_product == 0.0:
        return 0.0

    norm1 = math.sqrt(sum(v * v for v in vec1.values()))
    norm2 = math.sqrt(sum(v * v for v in vec2.values()))

    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0

    return dot_product / (norm1 * norm2)


def pearson_correlation(
    ratings1: dict[K, float],
    ratings2: dict[K, float],
    min_common: int = 1,
) -> float:
    """Compute Pearson correlation coefficient between two rating vectors on common items.

    Formula:
        r(u, v) = sum_{i in I_{uv}} (r_{u,i} - r_bar_u) * (r_{v,i} - r_bar_v) /
                  ( sqrt(sum (r_{u,i} - r_bar_u)^2) * sqrt(sum (r_{v,i} - r_bar_v)^2) )

        where I_{uv} is the set of items co-rated by u and v, and r_bar_u, r_bar_v are
        the means of ratings on the co-rated items.

    Time Complexity:
        O(min(|ratings1|, |ratings2|)) to find intersection and compute statistics.

    Args:
        ratings1: First user's ratings mapping item_id -> rating.
        ratings2: Second user's ratings mapping item_id -> rating.
        min_common: Minimum number of co-rated items required.

    Returns:
        float: Pearson correlation in range [-1.0, 1.0], or 0.0 if insufficient overlap
               or zero variance.
    """
    if not ratings1 or not ratings2:
        return 0.0

    common_keys = [k for k in ratings1 if k in ratings2]
    if len(common_keys) < max(1, min_common):
        return 0.0

    # Calculate means over common items
    n = len(common_keys)
    sum1 = sum(ratings1[k] for k in common_keys)
    sum2 = sum(ratings2[k] for k in common_keys)
    mean1 = sum1 / n
    mean2 = sum2 / n

    numerator = 0.0
    var1 = 0.0
    var2 = 0.0

    for k in common_keys:
        diff1 = ratings1[k] - mean1
        diff2 = ratings2[k] - mean2
        numerator += diff1 * diff2
        var1 += diff1 * diff1
        var2 += diff2 * diff2

    denominator = math.sqrt(var1 * var2)
    if denominator == 0.0:
        # Zero variance means all co-rated items have identical values
        return 0.0

    return numerator / denominator


def jaccard_similarity(
    set1: set[Any] | list[Any],
    set2: set[Any] | list[Any],
) -> float:
    """Compute Jaccard similarity coefficient between two sets or collections.

    Formula:
        J(A, B) = |A cap B| / |A cup B|

    Time Complexity:
        O(|A| + |B|) for set creation and intersection/union.

    Args:
        set1: First collection of elements.
        set2: Second collection of elements.

    Returns:
        float: Jaccard similarity in [0.0, 1.0], or 0.0 if both collections are empty.
    """
    s1 = set(set1)
    s2 = set(set2)

    if not s1 and not s2:
        return 0.0

    intersection_size = len(s1.intersection(s2))
    union_size = len(s1.union(s2))

    if union_size == 0:
        return 0.0

    return intersection_size / union_size


def adjusted_cosine_similarity(
    item1_ratings: dict[int, float],
    item2_ratings: dict[int, float],
    user_means: dict[int, float],
    min_common: int = 1,
) -> float:
    """Compute Adjusted Cosine similarity between two items.

    In item-based collaborative filtering, adjusted cosine similarity offsets
    differences in user rating scales by subtracting each user's average rating
    across all items they rated.

    Formula:
        sim(i, j) = sum_{u in U_{ij}} (r_{u,i} - r_bar_u) * (r_{u,j} - r_bar_u) /
                    ( sqrt(sum (r_{u,i} - r_bar_u)^2) * sqrt(sum (r_{u,j} - r_bar_u)^2) )

        where U_{ij} is the set of users who rated both item i and item j, and
        r_bar_u is user u's overall average rating across all rated items.

    Time Complexity:
        O(min(|item1_ratings|, |item2_ratings|)).

    Args:
        item1_ratings: Mapping user_id -> rating for item 1.
        item2_ratings: Mapping user_id -> rating for item 2.
        user_means: Mapping user_id -> overall mean rating for that user.
        min_common: Minimum number of co-raters required.

    Returns:
        float: Adjusted cosine similarity in range [-1.0, 1.0], or 0.0 if undefined.
    """
    if not item1_ratings or not item2_ratings:
        return 0.0

    common_users = [u for u in item1_ratings if u in item2_ratings]
    if len(common_users) < max(1, min_common):
        return 0.0

    numerator = 0.0
    var1 = 0.0
    var2 = 0.0

    for u in common_users:
        u_mean = user_means.get(u, 0.0)
        diff1 = item1_ratings[u] - u_mean
        diff2 = item2_ratings[u] - u_mean
        numerator += diff1 * diff2
        var1 += diff1 * diff1
        var2 += diff2 * diff2

    denominator = math.sqrt(var1 * var2)
    if denominator == 0.0:
        return 0.0

    return numerator / denominator
