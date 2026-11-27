"""Command-line interface for the CineMatch recommendation system.

Provides clean tabular display, algorithmic comparisons, cold-start onboarding,
evaluations, hyperparameter tuning, and export capabilities.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from cinematch.cold_start import ColdStartHandler
from cinematch.config import (
    DEFAULT_TOP_N,
)
from cinematch.engine import CineMatchEngine
from cinematch.evaluation import grid_search_cf
from cinematch.models import EvaluationResult, Recommendation
from cinematch.storage import export_recommendations_csv, export_recommendations_json

logger = logging.getLogger(__name__)


def print_table(
    headers: list[str],
    rows: list[list[str]],
    title: str | None = None,
) -> None:
    """Print an aligned ASCII table.

    Args:
        headers: List of column header names.
        rows: List of string rows.
        title: Optional title header above table.
    """
    if not headers:
        return

    col_widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            if idx < len(col_widths):
                col_widths[idx] = max(col_widths[idx], len(str(cell)))

    # Formatting components
    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    header_line = (
        "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    )

    if title:
        print(f"\n=== {title} ===")
    print(sep)
    print(header_line)
    print(sep)
    for row in rows:
        formatted_cells = [
            str(row[i]).ljust(col_widths[i])
            if i < len(row)
            else "".ljust(col_widths[i])
            for i in range(len(col_widths))
        ]
        print("| " + " | ".join(formatted_cells) + " |")
    print(sep)


def display_recommendations(
    recommendations: Sequence[Recommendation],
    title: str = "Recommendations",
    elapsed_time: float | None = None,
) -> None:
    """Display recommendation objects in a clean table.

    Args:
        recommendations: Sequence of Recommendation objects.
        title: Table title.
        elapsed_time: Optional query execution duration in seconds.
    """
    if not recommendations:
        print("\nNo recommendations found matching the criteria.")
        return

    headers = ["Rank", "Title", "Year", "Genres", "Score", "Reason"]
    rows: list[list[str]] = []

    for rank, rec in enumerate(recommendations, start=1):
        genres_str = ", ".join(rec.genres[:2]) if rec.genres else "-"
        year_str = str(rec.year) if rec.year else "-"
        score_str = f"{rec.score:.2f}★"
        rows.append(
            [
                str(rank),
                rec.title[:35],
                year_str,
                genres_str[:22],
                score_str,
                rec.explanation[:45],
            ]
        )

    table_title = title
    if elapsed_time is not None:
        table_title += f" (computed in {elapsed_time * 1000.0:.1f}ms)"

    print_table(headers, rows, title=table_title)


def display_evaluation_results(results: list[EvaluationResult]) -> None:
    """Print an evaluation benchmark comparison table.

    Args:
        results: List of EvaluationResult instances.
    """
    headers = [
        "Algorithm",
        "RMSE",
        "MAE",
        "Precision@K",
        "Recall@K",
        "NDCG@K",
        "Coverage",
    ]
    rows: list[list[str]] = []

    for r in results:
        rows.append(
            [
                r.algorithm,
                f"{r.rmse:.4f}",
                f"{r.mae:.4f}",
                f"{r.precision_at_k:.4f}",
                f"{r.recall_at_k:.4f}",
                f"{r.ndcg_at_k:.4f}",
                f"{r.catalog_coverage:.1%}",
            ]
        )

    print_table(
        headers,
        rows,
        title=f"Offline Evaluation Benchmark (K={results[0].k if results else 10})",
    )


def run_interactive_new_user(engine: CineMatchEngine) -> None:
    """Run an interactive onboarding flow for a brand new user."""
    cold_start = ColdStartHandler(engine.dataset)
    print("\n" + "=" * 50)
    print("🎬 CineMatch - New User Onboarding")
    print("=" * 50)
    print("Choose onboarding mode:")
    print("  1. Pick your favorite genres")
    print("  2. Rate sample movies")

    try:
        choice = input("Enter choice (1 or 2): ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nExiting onboarding.")
        return

    if choice == "1":
        available_genres = engine.dataset.all_genres
        print("\nAvailable genres:")
        for idx, g in enumerate(available_genres, start=1):
            print(f"  {idx:2d}. {g}")

        try:
            sel = input(
                "\nEnter genre numbers separated by comma (e.g. 1, 3): "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting onboarding.")
            return

        picked_genres: list[str] = []
        for part in sel.split(","):
            part = part.strip()
            if part.isdigit():
                num = int(part)
                if 1 <= num <= len(available_genres):
                    picked_genres.append(available_genres[num - 1])

        if not picked_genres:
            print("No valid genres selected. Using defaults.")
            picked_genres = ["Sci-Fi", "Action"]

        print(f"\nGenerating recommendations for genres: {', '.join(picked_genres)}...")
        recs = cold_start.recommend_for_new_user_by_genres(picked_genres, top_n=10)
        display_recommendations(recs, title="Cold-Start Recommendations")

    else:
        # Rate sample movies
        sample_ids = list(engine.dataset.movies.keys())[:5]
        user_ratings: dict[int, float] = {}
        print(
            "\nPlease rate the following movies (1.0 to 5.0 stars, or press Enter to skip):"
        )

        for mid in sample_ids:
            movie = engine.dataset.movies[mid]
            try:
                ans = input(
                    f"  '{movie.title}' ({', '.join(movie.genres[:2])}): "
                ).strip()
                if ans:
                    val = float(ans)
                    user_ratings[mid] = max(1.0, min(5.0, val))
            except (KeyboardInterrupt, EOFError):
                print("\nExiting onboarding.")
                return
            except ValueError:
                continue

        if not user_ratings:
            print("No ratings provided.")
            return

        print(
            f"\nGenerating recommendations based on your {len(user_ratings)} rating(s)..."
        )
        recs = cold_start.recommend_for_new_user_by_ratings(user_ratings, top_n=10)
        display_recommendations(
            recs, title="Personalized Recommendations from Sample Ratings"
        )


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        args: Command line arguments list or None for sys.argv.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        prog="cinematch",
        description="CineMatch: Production-grade Movie Recommendation System",
    )
    parser.add_argument(
        "--user",
        type=int,
        help="Target user ID for personalized recommendations",
    )
    parser.add_argument(
        "--algo",
        choices=["user-cf", "item-cf", "content", "hybrid", "popular"],
        default="hybrid",
        help="Recommendation algorithm to use (default: hybrid)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=DEFAULT_TOP_N,
        help="Number of recommendations to return (default: 10)",
    )
    parser.add_argument(
        "--similar-to",
        type=str,
        help="Find movies content-wise similar to a movie title",
    )
    parser.add_argument(
        "--genre",
        type=str,
        help="Filter recommendations to a specific genre",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        help="Filter movies released on or after this year",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        help="Filter movies released on or before this year",
    )
    parser.add_argument(
        "--min-rating",
        type=float,
        help="Filter movies with predicted rating at or above this score",
    )
    parser.add_argument(
        "--diversity",
        type=float,
        default=1.0,
        help="MMR diversity trade-off lambda (0.0 = maximum diversity, 1.0 = pure relevance)",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run offline evaluation benchmark across all algorithms",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare recommendations across all algorithms side by side for a user",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyperparameter grid search for collaborative filtering",
    )
    parser.add_argument(
        "--new-user",
        action="store_true",
        help="Interactive cold-start onboarding for a new user",
    )
    parser.add_argument(
        "--export",
        type=str,
        help="Export recommendations to a CSV or JSON file",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="Custom dataset path (directory or movies.csv path)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging output",
    )
    return parser.parse_args(args)


def main(args: Sequence[str] | None = None) -> int:
    """CLI execution entrypoint.

    Args:
        args: Optional list of CLI argument strings.

    Returns:
        int: Exit status code (0 for success, non-zero for error).
    """
    opts = parse_args(args)

    # Configure logging
    log_level = logging.DEBUG if opts.debug else logging.WARNING
    logging.basicConfig(
        level=log_level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    try:
        engine = CineMatchEngine(dataset_path=opts.dataset)
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr)
        return 1

    # Route subcommands
    try:
        if opts.new_user:
            run_interactive_new_user(engine)
            return 0

        if opts.evaluate:
            print("\nRunning offline evaluation on train/test split...")
            results = engine.run_evaluation(k=opts.top)
            display_evaluation_results(results)
            return 0

        if opts.tune:
            print("\nRunning hyperparameter grid search on collaborative filtering...")
            tuning = grid_search_cf(engine.dataset)
            best = tuning["best_config"]
            print(
                f"\nBest CF Configuration: k={best['k']}, metric={best['metric']} (RMSE: {best['rmse']:.4f})"
            )
            return 0

        if opts.similar_to:
            movie = engine.find_movie_by_title(opts.similar_to)
            if not movie:
                print(f"Movie not found: '{opts.similar_to}'", file=sys.stderr)
                return 1
            recs = engine.cb_engine.similar_movies(movie.movie_id, top_n=opts.top)
            display_recommendations(recs, title=f"Movies similar to '{movie.title}'")
            if opts.export:
                if opts.export.endswith(".json"):
                    export_recommendations_json(recs, opts.export)
                else:
                    export_recommendations_csv(recs, opts.export)
                print(f"\nRecommendations exported to {opts.export}")
            return 0

        if opts.compare:
            target_user = opts.user if opts.user is not None else 1
            print(f"\nComparing all algorithms for User {target_user}:")
            comparison = engine.compare_algorithms(user_id=target_user, top_n=opts.top)
            for algo_name, recs in comparison.items():
                display_recommendations(recs, title=f"Algorithm: {algo_name.upper()}")
            return 0

        # Standard recommendations
        user_id = opts.user if opts.user is not None else 1
        recs, elapsed = engine.recommend(
            user_id=user_id,
            algo=opts.algo,
            top_n=opts.top,
            diversity=opts.diversity,
            genre=opts.genre,
            min_year=opts.min_year,
            max_year=opts.max_year,
            min_rating=opts.min_rating,
        )

        display_recommendations(
            recs,
            title=f"Top {len(recs)} Recommendations for User {user_id} [{opts.algo.upper()}]",
            elapsed_time=elapsed,
        )

        if opts.export and recs:
            if opts.export.endswith(".json"):
                export_recommendations_json(recs, opts.export)
            else:
                export_recommendations_csv(recs, opts.export)
            print(f"\nRecommendations exported to {opts.export}")

        return 0

    except (KeyboardInterrupt, EOFError):
        print("\nOperation cancelled by user.")
        return 0
    except Exception as e:
        logger.exception("Unexpected error in CLI execution: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
