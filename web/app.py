"""Flask Web UI and REST API for CineMatch recommendation system."""

from __future__ import annotations

import csv
import io
import json
import logging
import sys
from pathlib import Path

# Ensure src/ is importable when executed directly without prior pip install
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flask import Flask, Response, jsonify, render_template, request

from cinematch.cold_start import ColdStartHandler
from cinematch.config import DATA_DIR
from cinematch.engine import CineMatchEngine

logger = logging.getLogger(__name__)

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = Flask(__name__, template_folder=str(TEMPLATE_DIR), static_folder=str(STATIC_DIR))

# Initialize engine instance
engine = CineMatchEngine(dataset_path=str(DATA_DIR))
cold_start = ColdStartHandler(engine.dataset)


@app.route("/")
def index() -> str:
    """Render the single-page application dashboard."""
    return render_template("index.html")


@app.route("/health")
def health() -> Response:
    """Healthcheck endpoint for monitoring and container orchestration."""
    return jsonify(
        {
            "status": "healthy",
            "service": "cinematch",
            "movies_count": len(engine.dataset.movies),
            "ratings_count": len(engine.dataset.ratings),
            "users_count": len(engine.dataset.user_ratings),
        }
    )


@app.route("/api/users")
def get_users() -> Response:
    """List available users with summary statistics."""
    users_data = []
    for uid in sorted(engine.dataset.user_ratings.keys()):
        rats = engine.dataset.user_ratings[uid]
        mean_r = engine.dataset.user_means.get(uid, 0.0)
        users_data.append(
            {
                "user_id": uid,
                "ratings_count": len(rats),
                "mean_rating": round(mean_r, 2),
            }
        )
    return jsonify(users_data)


@app.route("/api/movies")
def get_movies() -> Response:
    """List or search catalog movies."""
    query = request.args.get("query", "").strip().lower()
    genre = request.args.get("genre", "").strip()
    limit = min(100, int(request.args.get("limit", 65)))

    results = []
    for _mid, m in engine.dataset.movies.items():
        if (
            query
            and query not in m.title.lower()
            and query not in m.description.lower()
        ):
            continue
        if genre and genre.lower() not in [g.lower() for g in m.genres]:
            continue
        results.append(m.to_dict())
        if len(results) >= limit:
            break

    return jsonify(
        {
            "total": len(results),
            "genres": engine.dataset.all_genres,
            "movies": results,
        }
    )


@app.route("/api/recommend")
def get_recommendations() -> Response:
    """Generate recommendations based on query parameters."""
    try:
        user_id = int(request.args.get("user", 1))
    except ValueError:
        return jsonify({"error": "Invalid user ID"}), 400

    algo = request.args.get("algo", "hybrid").strip().lower()
    top_n = min(50, max(1, int(request.args.get("top", 10))))

    try:
        diversity = float(request.args.get("diversity", 1.0))
        diversity = max(0.0, min(1.0, diversity))
    except ValueError:
        diversity = 1.0

    genre = request.args.get("genre", "").strip() or None

    min_year = None
    if request.args.get("min_year"):
        try:
            min_year = int(request.args["min_year"])
        except ValueError:
            pass

    max_year = None
    if request.args.get("max_year"):
        try:
            max_year = int(request.args["max_year"])
        except ValueError:
            pass

    min_rating = None
    if request.args.get("min_rating"):
        try:
            min_rating = float(request.args["min_rating"])
        except ValueError:
            pass

    recs, elapsed = engine.recommend(
        user_id=user_id,
        algo=algo,
        top_n=top_n,
        diversity=diversity,
        genre=genre,
        min_year=min_year,
        max_year=max_year,
        min_rating=min_rating,
    )

    return jsonify(
        {
            "user_id": user_id,
            "algorithm": algo,
            "count": len(recs),
            "elapsed_ms": round(elapsed * 1000.0, 2),
            "recommendations": [r.to_dict() for r in recs],
        }
    )


@app.route("/api/similar/<int:movie_id>")
def get_similar_movies(movie_id: int) -> Response:
    """Get content-wise similar movies to a given movie ID."""
    if movie_id not in engine.dataset.movies:
        return jsonify({"error": f"Movie {movie_id} not found"}), 404

    top_n = min(20, max(1, int(request.args.get("top", 10))))
    recs = engine.cb_engine.similar_movies(movie_id, top_n=top_n)
    target_movie = engine.dataset.movies[movie_id]

    return jsonify(
        {
            "target_movie": target_movie.to_dict(),
            "similar_movies": [r.to_dict() for r in recs],
        }
    )


@app.route("/api/rate", methods=["POST"])
def post_rate() -> Response:
    """Submit or update a movie rating."""
    data = request.get_json(silent=True) or {}
    try:
        user_id = int(data.get("user_id"))
        movie_id = int(data.get("movie_id"))
        rating_val = float(data.get("rating"))
    except (TypeError, ValueError):
        return jsonify(
            {"error": "user_id, movie_id, and rating (1.0-5.0) are required"}
        ), 400

    if movie_id not in engine.dataset.movies:
        return jsonify({"error": f"Movie {movie_id} does not exist"}), 404

    recorded = engine.add_user_rating(
        user_id=user_id, movie_id=movie_id, rating_val=rating_val
    )
    return jsonify(
        {
            "message": "Rating saved successfully",
            "rating": recorded.to_dict(),
        }
    )


@app.route("/api/compare")
def get_comparison() -> Response:
    """Get side-by-side recommendations across algorithms."""
    try:
        user_id = int(request.args.get("user", 1))
    except ValueError:
        return jsonify({"error": "Invalid user ID"}), 400

    top_n = min(20, max(1, int(request.args.get("top", 5))))
    comparison = engine.compare_algorithms(user_id=user_id, top_n=top_n)

    serialized = {
        algo: [r.to_dict() for r in recs] for algo, recs in comparison.items()
    }
    return jsonify(
        {
            "user_id": user_id,
            "comparison": serialized,
        }
    )


@app.route("/api/evaluate")
def get_evaluation() -> Response:
    """Run and return offline evaluation benchmarks."""
    k = min(20, max(1, int(request.args.get("k", 10))))
    results = engine.run_evaluation(k=k)
    return jsonify(
        {
            "k": k,
            "results": [r.to_dict() for r in results],
        }
    )


@app.route("/api/new-user", methods=["POST"])
def post_new_user() -> Response:
    """Generate instant cold-start recommendations for onboarding."""
    data = request.get_json(silent=True) or {}
    genres = data.get("genres", [])
    raw_ratings = data.get("ratings", {})

    top_n = min(20, max(1, int(data.get("top", 10))))

    if raw_ratings:
        seed_ratings = {int(k): float(v) for k, v in raw_ratings.items()}
        recs = cold_start.recommend_for_new_user_by_ratings(seed_ratings, top_n=top_n)
    elif genres:
        recs = cold_start.recommend_for_new_user_by_genres(genres, top_n=top_n)
    else:
        recs = engine.popularity.recommend(top_n=top_n)

    return jsonify(
        {
            "recommendations": [r.to_dict() for r in recs],
        }
    )


@app.route("/api/export")
def export_recs() -> Response:
    """Export recommendations as CSV or JSON file."""
    user_id = int(request.args.get("user", 1))
    algo = request.args.get("algo", "hybrid")
    fmt = request.args.get("format", "csv").lower()
    top_n = min(50, int(request.args.get("top", 20)))

    recs, _ = engine.recommend(user_id=user_id, algo=algo, top_n=top_n)

    if fmt == "json":
        data_str = json.dumps([r.to_dict() for r in recs], indent=2)
        return Response(
            data_str,
            mimetype="application/json",
            headers={
                "Content-Disposition": f"attachment;filename=recommendations_user_{user_id}_{algo}.json"
            },
        )

    # CSV format
    si = io.StringIO()
    writer = csv.writer(si)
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
    for idx, r in enumerate(recs, start=1):
        writer.writerow(
            [
                idx,
                r.movie_id,
                r.title,
                r.year or "",
                "|".join(r.genres),
                f"{r.score:.2f}",
                r.algorithm,
                r.explanation,
            ]
        )

    return Response(
        si.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition": f"attachment;filename=recommendations_user_{user_id}_{algo}.csv"
        },
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
