"""Maximal Marginal Relevance (MMR) diversity re-ranking."""

from __future__ import annotations

from collections.abc import Sequence

from cinematch.content_based import ContentBasedRecommender
from cinematch.models import Recommendation
from cinematch.similarity import cosine_similarity


def apply_mmr(
    candidates: Sequence[Recommendation],
    cb_engine: ContentBasedRecommender,
    diversity_lambda: float = 0.8,
    top_n: int = 10,
) -> list[Recommendation]:
    """Re-rank recommendation candidates using Maximal Marginal Relevance (MMR).

    Formula:
        MMR = arg max_{d in C \\ S} [ lambda * Sim_1(d, query) - (1 - lambda) * max_{s in S} Sim_2(d, s) ]

        where:
        - lambda in [0, 1] controls trade-off between relevance and diversity.
          lambda = 1.0 gives pure original ranking.
          lambda = 0.0 maximizes diversity.
        - Sim_1 is normalized candidate score.
        - Sim_2 is content similarity between candidate d and already selected item s.

    Args:
        candidates: Pre-ranked recommendations.
        cb_engine: Content-based engine providing movie feature vectors.
        diversity_lambda: Weight on relevance vs novelty/diversity.
        top_n: Number of final results to produce.

    Returns:
        list[Recommendation]: Re-ranked diverse recommendations.
    """
    if not candidates or top_n <= 0:
        return []

    # If lambda is 1.0 (or close), return top_n as is
    if diversity_lambda >= 0.999:
        return list(candidates[:top_n])

    pool = list(candidates)
    selected: list[Recommendation] = []
    selected_ids: set[int] = set()

    # Normalize candidate scores to [0, 1] for balanced MMR calculation
    max_score = max(c.score for c in pool) if pool else 1.0
    min_score = min(c.score for c in pool) if pool else 0.0
    score_range = max_score - min_score if max_score > min_score else 1.0

    # Pick the top candidate as first item
    first_choice = pool.pop(0)
    selected.append(first_choice)
    selected_ids.add(first_choice.movie_id)

    while pool and len(selected) < top_n:
        best_score = -float("inf")
        best_idx = -1

        for idx, candidate in enumerate(pool):
            norm_rel = (candidate.score - min_score) / score_range
            c_vec = cb_engine.movie_vectors.get(candidate.movie_id, {})

            # Max similarity to already selected items
            max_sim_to_selected = 0.0
            for sel in selected:
                s_vec = cb_engine.movie_vectors.get(sel.movie_id, {})
                sim = cosine_similarity(c_vec, s_vec)
                if sim > max_sim_to_selected:
                    max_sim_to_selected = sim

            # MMR formula
            mmr_val = (diversity_lambda * norm_rel) - (
                (1.0 - diversity_lambda) * max_sim_to_selected
            )

            if mmr_val > best_score:
                best_score = mmr_val
                best_idx = idx

        if best_idx >= 0:
            chosen = pool.pop(best_idx)
            selected.append(chosen)
            selected_ids.add(chosen.movie_id)
        else:
            break

    return selected
