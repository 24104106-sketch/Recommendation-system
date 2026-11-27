"""Cold start handlers for CineMatch.

Provides strategies for:
1. New user picking favorite genres
2. New user rating a small seed set (e.g. 5 movies)
3. New item with no user ratings
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from cinematch.content_based import ContentBasedRecommender, tokenize
from cinematch.dataset import Dataset
from cinematch.models import Movie, Recommendation
from cinematch.popularity import BayesianPopularityRecommender
from cinematch.similarity import cosine_similarity


class ColdStartHandler:
    """Handles cold-start scenarios for new users and new items.

    Mathematical Approaches:
    - Genre preference: Constructs a pseudo TF-IDF profile vector from chosen
      genres and ranks catalog items by cosine similarity, boosted by Bayesian popularity.
    - Seed ratings: Constructs an instant user profile and executes Content-Based
      ranking on the catalog.
    - New item: Computes item's content vector and identifies existing users
      whose profile vectors have highest cosine similarity to this item.
    """

    def __init__(self, dataset: Dataset) -> None:
        """Initialize handler with dataset.

        Args:
            dataset: CineMatch dataset instance.
        """
        self.dataset = dataset
        self.cb_engine = ContentBasedRecommender(dataset)
        self.pop_engine = BayesianPopularityRecommender(dataset)

    def recommend_for_new_user_by_genres(
        self,
        genres: Sequence[str],
        top_n: int = 10,
    ) -> list[Recommendation]:
        """Generate recommendations for a brand new user who picked favorite genres.

        Args:
            genres: List of selected genre names (e.g. ["Sci-Fi", "Action"]).
            top_n: Number of recommendations to return.

        Returns:
            list[Recommendation]: Ranked list of recommendations.
        """
        if not genres:
            return self.pop_engine.recommend(top_n=top_n)

        # Build pseudo-profile vector from genres
        pseudo_doc = " ".join(genres)
        tokens = tokenize(pseudo_doc)
        if not tokens:
            return self.pop_engine.recommend(top_n=top_n)

        vec: dict[str, float] = {}
        for t in tokens:
            if t in self.cb_engine.idf:
                vec[t] = self.cb_engine.idf[t]

        norm = math.sqrt(sum(v * v for v in vec.values()))
        pseudo_profile = {k: v / norm for k, v in vec.items()} if norm > 0 else {}

        selected_genres_set = {g.strip().lower() for g in genres}
        scored: list[tuple[float, int]] = []

        for mid, movie in self.dataset.movies.items():
            m_vec = self.cb_engine.movie_vectors.get(mid, {})
            sim = cosine_similarity(pseudo_profile, m_vec)
            pop_score = self.pop_engine.predict_score(mid)

            # Check overlap of movie genres with selected genres
            movie_genres_lower = {g.lower() for g in movie.genres}
            overlap = len(selected_genres_set.intersection(movie_genres_lower))

            # Composite score: content similarity + popularity prior + overlap bonus
            composite = (
                (0.5 * (1.0 + 4.0 * sim))
                + (0.3 * pop_score)
                + (0.2 * min(5.0, 1.0 + overlap))
            )
            scored.append((composite, mid))

        scored.sort(key=lambda x: (-x[0], x[1]))

        results: list[Recommendation] = []
        for score, mid in scored[:top_n]:
            movie = self.dataset.movies[mid]
            shared = [g for g in movie.genres if g.lower() in selected_genres_set]
            reason = (
                f"Matches your chosen genres ({', '.join(shared or movie.genres[:2])})"
            )

            results.append(
                Recommendation(
                    movie_id=mid,
                    title=movie.title,
                    score=score,
                    algorithm="cold-start-genre",
                    explanation=reason,
                    year=movie.year,
                    genres=movie.genres,
                    confidence=0.75,
                )
            )

        return results

    def recommend_for_new_user_by_ratings(
        self,
        seed_ratings: dict[int, float],
        top_n: int = 10,
    ) -> list[Recommendation]:
        """Generate recommendations for a new user who rated a small batch of seed movies.

        Args:
            seed_ratings: Mapping movie_id -> rating.
            top_n: Number of recommendations to return.

        Returns:
            list[Recommendation]: Ranked list of recommendations.
        """
        if not seed_ratings:
            return self.pop_engine.recommend(top_n=top_n)

        profile = self.cb_engine.build_user_profile(seed_ratings)
        already_rated = set(seed_ratings.keys())

        scored: list[tuple[float, int]] = []
        for mid, m_vec in self.cb_engine.movie_vectors.items():
            if mid in already_rated:
                continue
            sim = cosine_similarity(profile, m_vec)
            pred_score = 1.0 + (4.0 * max(0.0, sim))
            scored.append((pred_score, mid))

        scored.sort(key=lambda x: (-x[0], x[1]))

        # Find best rated seed movie for explanation
        fav_mid = max(seed_ratings.keys(), key=lambda m: seed_ratings[m])
        fav_title = (
            self.dataset.movies[fav_mid].title
            if fav_mid in self.dataset.movies
            else "favorite movies"
        )

        results: list[Recommendation] = []
        for score, mid in scored[:top_n]:
            movie = self.dataset.movies[mid]
            results.append(
                Recommendation(
                    movie_id=mid,
                    title=movie.title,
                    score=score,
                    algorithm="cold-start-seed",
                    explanation=f"Based on your rating for '{fav_title}'",
                    year=movie.year,
                    genres=movie.genres,
                    confidence=0.8,
                )
            )

        return results

    def recommend_new_item_to_users(
        self,
        movie: Movie,
        top_n_users: int = 10,
    ) -> list[tuple[int, float]]:
        """Identify existing users who would most likely enjoy a brand new unrated movie.

        Args:
            movie: The newly added Movie instance.
            top_n_users: Number of target users to return.

        Returns:
            list[tuple[int, float]]: Ranked list of (user_id, match_affinity_score).
        """
        # Create temporary vector for the new movie
        terms: list[str] = []
        for g in movie.genres:
            terms.extend(tokenize(g) * 3)
        for t in movie.tags:
            terms.extend(tokenize(t) * 2)
        terms.extend(tokenize(movie.title) * 2)
        if movie.description:
            terms.extend(tokenize(movie.description))

        if not terms:
            return []

        doc_len = float(len(terms))
        from collections import Counter

        counts = Counter(terms)
        vec: dict[str, float] = {}
        for t, c in counts.items():
            idf = self.cb_engine.idf.get(t, 1.0)
            vec[t] = (c / doc_len) * idf

        norm = math.sqrt(sum(v * v for v in vec.values()))
        new_vec = {k: v / norm for k, v in vec.items()} if norm > 0 else {}

        user_scores: list[tuple[float, int]] = []
        for uid, u_ratings in self.dataset.user_ratings.items():
            u_profile = self.cb_engine.build_user_profile(u_ratings)
            sim = cosine_similarity(u_profile, new_vec)
            user_scores.append((sim, uid))

        user_scores.sort(key=lambda x: (-x[0], x[1]))
        return [(uid, sim) for sim, uid in user_scores[:top_n_users]]
