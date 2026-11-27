"""Content-based recommendation engine using pure Python TF-IDF.

Calculates term frequencies, smoothed inverse document frequency, and
cosine similarities over movie metadata (genres, tags, description, title).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from cinematch.dataset import Dataset
from cinematch.models import Recommendation
from cinematch.similarity import cosine_similarity

# Standard English stop words
STOP_WORDS = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "aren't",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can't",
    "cannot",
    "could",
    "couldn't",
    "did",
    "didn't",
    "do",
    "does",
    "doesn't",
    "doing",
    "don't",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "hadn't",
    "has",
    "hasn't",
    "have",
    "haven't",
    "having",
    "he",
    "he'd",
    "he'll",
    "he's",
    "her",
    "here",
    "here's",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "how's",
    "i",
    "i'd",
    "i'll",
    "i'm",
    "i've",
    "if",
    "in",
    "into",
    "is",
    "isn't",
    "it",
    "it's",
    "its",
    "itself",
    "let's",
    "me",
    "more",
    "most",
    "mustn't",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "ought",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "shan't",
    "she",
    "she'd",
    "she'll",
    "she's",
    "should",
    "shouldn't",
    "so",
    "some",
    "such",
    "than",
    "that",
    "that's",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "there's",
    "these",
    "they",
    "they'd",
    "they'll",
    "they're",
    "they've",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "wasn't",
    "we",
    "we'd",
    "we'll",
    "we're",
    "we've",
    "were",
    "weren't",
    "what",
    "what's",
    "when",
    "when's",
    "where",
    "where's",
    "which",
    "while",
    "who",
    "who's",
    "whom",
    "why",
    "why's",
    "with",
    "won't",
    "would",
    "wouldn't",
    "you",
    "you'd",
    "you'll",
    "you're",
    "you've",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "whoever",
    "also",
}

TOKEN_PATTERN = re.compile(r"\b[a-zA-Z0-9_\-]{2,}\b")


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric tokens, filtering stop words.

    Args:
        text: Raw text string.

    Returns:
        list[str]: Filtered list of tokens.
    """
    raw_tokens = TOKEN_PATTERN.findall(text.lower())
    return [t for t in raw_tokens if t not in STOP_WORDS]


class ContentBasedRecommender:
    """Content-Based Recommender using TF-IDF feature representations.

    Features are built from:
    - Genres (weighted x3)
    - Tags (weighted x2)
    - Title tokens (weighted x2)
    - Description tokens (weighted x1)

    Mathematical Formulas:
        TF(t, d) = count(t in d) / length(d)
        IDF(t) = ln((1 + N) / (1 + DF(t))) + 1
        TF-IDF(t, d) = TF(t, d) * IDF(t)
        v_norm(d) = v(d) / ||v(d)||_2

    Time Complexity:
        - Fitting: O(D * L + V) where D is number of movies, L is average doc length,
          and V is vocabulary size.
        - User profile build: O(|R_u| * V_doc).
        - Recommendation ranking: O(D * V_avg).
    """

    def __init__(self, dataset: Dataset) -> None:
        """Initialize recommender with dataset and compute TF-IDF representations."""
        self.dataset = dataset
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.movie_vectors: dict[int, dict[str, float]] = {}
        self._fit()

    def _fit(self) -> None:
        """Compute vocabulary, IDF weights, and normalized TF-IDF movie vectors."""
        n_docs = len(self.dataset.movies)
        if n_docs == 0:
            return

        doc_terms: dict[int, list[str]] = {}
        df_counter: Counter[str] = Counter()

        for mid, movie in self.dataset.movies.items():
            terms: list[str] = []

            # Genre tokens with high weight
            for g in movie.genres:
                g_tokens = tokenize(g)
                terms.extend(g_tokens * 3)

            # Tag tokens with medium-high weight
            for t in movie.tags:
                t_tokens = tokenize(t)
                terms.extend(t_tokens * 2)

            # Title tokens
            title_tokens = tokenize(movie.title)
            terms.extend(title_tokens * 2)

            # Description tokens
            if movie.description:
                desc_tokens = tokenize(movie.description)
                terms.extend(desc_tokens)

            doc_terms[mid] = terms
            unique_terms = set(terms)
            for term in unique_terms:
                df_counter[term] += 1

        # Calculate smooth IDF: ln((1 + N) / (1 + DF)) + 1
        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in df_counter.items()
        }

        # Calculate normalized TF-IDF vector per movie
        for mid, terms in doc_terms.items():
            if not terms:
                self.movie_vectors[mid] = {}
                continue

            doc_len = float(len(terms))
            tf_counts = Counter(terms)
            vec: dict[str, float] = {}

            for term, count in tf_counts.items():
                tf = count / doc_len
                vec[term] = tf * self.idf[term]

            # Normalize to unit length
            norm = math.sqrt(sum(v * v for v in vec.values()))
            if norm > 0.0:
                self.movie_vectors[mid] = {k: v / norm for k, v in vec.items()}
            else:
                self.movie_vectors[mid] = {}

    def build_user_profile(
        self,
        user_ratings: dict[int, float],
        baseline_rating: float = 3.0,
    ) -> dict[str, float]:
        """Build user preference vector as a weighted sum of rated movie vectors.

        Formula:
            u_vec = sum_{m in R_u} (r_{u, m} - baseline) * v_norm(m)

        If all ratings are at or below baseline, weights are proportional to r / 5.0.

        Args:
            user_ratings: Mapping movie_id -> rating.
            baseline_rating: Neutral rating pivot.

        Returns:
            dict[str, float]: Normalized user profile TF-IDF vector.
        """
        if not user_ratings:
            return {}

        weights: dict[int, float] = {}
        has_positive = any(r > baseline_rating for r in user_ratings.values())

        for mid, rating in user_ratings.items():
            if mid not in self.movie_vectors:
                continue
            if has_positive:
                weights[mid] = rating - baseline_rating
            else:
                weights[mid] = rating / 5.0

        profile: dict[str, float] = {}
        for mid, w in weights.items():
            if w <= 0:
                continue
            m_vec = self.movie_vectors.get(mid, {})
            for term, val in m_vec.items():
                profile[term] = profile.get(term, 0.0) + (w * val)

        norm = math.sqrt(sum(v * v for v in profile.values()))
        if norm > 0.0:
            return {k: v / norm for k, v in profile.items()}
        return {}

    def predict_score(self, user_id: int, movie_id: int) -> float:
        """Predict affinity score scaled to 1.0 - 5.0 range.

        Args:
            user_id: Target user ID.
            movie_id: Target movie ID.

        Returns:
            float: Predicted score in [1.0, 5.0].
        """
        u_ratings = self.dataset.user_ratings.get(user_id, {})
        if not u_ratings or movie_id not in self.movie_vectors:
            return self.dataset.global_mean

        profile = self.build_user_profile(u_ratings)
        if not profile:
            return self.dataset.global_mean

        m_vec = self.movie_vectors.get(movie_id, {})
        sim = cosine_similarity(profile, m_vec)
        # Scale similarity [0, 1] to rating range [1.0, 5.0]
        return 1.0 + (4.0 * max(0.0, sim))

    def recommend(
        self,
        user_id: int,
        top_n: int = 10,
        exclude_rated: bool = True,
    ) -> list[Recommendation]:
        """Generate top-N content-based recommendations for a user.

        Args:
            user_id: Target user ID.
            top_n: Maximum recommendations to return.
            exclude_rated: Whether to filter out items user has already rated.

        Returns:
            list[Recommendation]: Ranked list of recommendations.
        """
        user_rats = self.dataset.user_ratings.get(user_id, {})
        if not user_rats:
            return []

        profile = self.build_user_profile(user_rats)
        if not profile:
            return []

        already_rated = set(user_rats.keys()) if exclude_rated else set()
        scored: list[tuple[float, int]] = []

        for mid, m_vec in self.movie_vectors.items():
            if mid in already_rated:
                continue
            sim = cosine_similarity(profile, m_vec)
            scored.append((sim, mid))

        # Sort descending by similarity, ties broken by movie_id ascending
        scored.sort(key=lambda x: (-x[0], x[1]))

        # Find user's favorite movie for explanation
        fav_movie_title = ""
        fav_movie_rating = 0.0
        for mid, r in sorted(user_rats.items(), key=lambda x: -x[1]):
            if mid in self.dataset.movies:
                fav_movie_title = self.dataset.movies[mid].title
                fav_movie_rating = r
                break

        results: list[Recommendation] = []
        for sim, mid in scored[:top_n]:
            movie = self.dataset.movies[mid]
            pred_rating = 1.0 + (4.0 * max(0.0, sim))
            genres_str = ", ".join(movie.genres[:2]) if movie.genres else "General"

            if fav_movie_title and fav_movie_rating >= 4.0:
                explanation = f"Matches themes in '{fav_movie_title}' and your liked {genres_str} films"
            else:
                explanation = f"Matches your taste profile in {genres_str}"

            results.append(
                Recommendation(
                    movie_id=mid,
                    title=movie.title,
                    score=pred_rating,
                    algorithm="content",
                    explanation=explanation,
                    year=movie.year,
                    genres=movie.genres,
                    confidence=max(0.0, min(1.0, sim)),
                )
            )

        return results

    def similar_movies(
        self,
        movie_id: int,
        top_n: int = 10,
    ) -> list[Recommendation]:
        """Find the top-N most similar movies to a given movie using TF-IDF cosine similarity.

        Args:
            movie_id: Target movie ID.
            top_n: Number of similar movies to retrieve.

        Returns:
            list[Recommendation]: Ranked similar movies.
        """
        target_vec = self.movie_vectors.get(movie_id)
        if not target_vec or movie_id not in self.dataset.movies:
            return []

        target_movie = self.dataset.movies[movie_id]
        scored: list[tuple[float, int]] = []

        for mid, m_vec in self.movie_vectors.items():
            if mid == movie_id:
                continue
            sim = cosine_similarity(target_vec, m_vec)
            scored.append((sim, mid))

        scored.sort(key=lambda x: (-x[0], x[1]))

        results: list[Recommendation] = []
        for sim, mid in scored[:top_n]:
            m = self.dataset.movies[mid]
            shared_genres = set(target_movie.genres).intersection(m.genres)
            if shared_genres:
                reason = f"Shares {', '.join(sorted(shared_genres))} with '{target_movie.title}'"
            else:
                reason = f"Thematically similar to '{target_movie.title}'"

            results.append(
                Recommendation(
                    movie_id=mid,
                    title=m.title,
                    score=sim,
                    algorithm="content-similar",
                    explanation=reason,
                    year=m.year,
                    genres=m.genres,
                    confidence=max(0.0, min(1.0, sim)),
                )
            )

        return results
