"""Tests for Flask Web UI and REST API endpoints."""

from __future__ import annotations

import json

import pytest
from flask.testing import FlaskClient

from web.app import app


@pytest.fixture
def client() -> FlaskClient:
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_index_route(client: FlaskClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert b"CineMatch" in res.data
    assert b"Hybrid Engine" in res.data


def test_health_route(client: FlaskClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "healthy"
    assert data["movies_count"] >= 60
    assert data["ratings_count"] >= 1000


def test_api_users(client: FlaskClient) -> None:
    res = client.get("/api/users")
    assert res.status_code == 200
    users = res.get_json()
    assert isinstance(users, list)
    assert len(users) >= 40
    assert "user_id" in users[0]
    assert "ratings_count" in users[0]


def test_api_movies(client: FlaskClient) -> None:
    res = client.get("/api/movies?genre=Sci-Fi&limit=5")
    assert res.status_code == 200
    data = res.get_json()
    assert "movies" in data
    assert len(data["movies"]) <= 5
    for m in data["movies"]:
        assert "Sci-Fi" in m["genres"]


def test_api_recommend(client: FlaskClient) -> None:
    res = client.get("/api/recommend?user=1&algo=hybrid&top=5&diversity=0.8")
    assert res.status_code == 200
    data = res.get_json()
    assert data["user_id"] == 1
    assert data["algorithm"] == "hybrid"
    assert len(data["recommendations"]) == 5
    assert "elapsed_ms" in data


def test_api_recommend_invalid_user(client: FlaskClient) -> None:
    res = client.get("/api/recommend?user=abc")
    assert res.status_code == 400


def test_api_similar_movies(client: FlaskClient) -> None:
    res = client.get("/api/similar/1?top=3")
    assert res.status_code == 200
    data = res.get_json()
    assert data["target_movie"]["movie_id"] == 1
    assert len(data["similar_movies"]) == 3


def test_api_similar_not_found(client: FlaskClient) -> None:
    res = client.get("/api/similar/999999")
    assert res.status_code == 404


def test_api_rate(client: FlaskClient) -> None:
    payload = {"user_id": 1, "movie_id": 1, "rating": 4.5}
    res = client.post("/api/rate", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert data["message"] == "Rating saved successfully"
    assert data["rating"]["rating"] == 4.5


def test_api_rate_invalid(client: FlaskClient) -> None:
    res = client.post("/api/rate", json={"user_id": "abc"})
    assert res.status_code == 400

    res2 = client.post(
        "/api/rate", json={"user_id": 1, "movie_id": 99999, "rating": 5.0}
    )
    assert res2.status_code == 404


def test_api_compare(client: FlaskClient) -> None:
    res = client.get("/api/compare?user=1&top=3")
    assert res.status_code == 200
    data = res.get_json()
    assert "comparison" in data
    assert "hybrid" in data["comparison"]
    assert "user-cf" in data["comparison"]


def test_api_evaluate(client: FlaskClient) -> None:
    res = client.get("/api/evaluate?k=5")
    assert res.status_code == 200
    data = res.get_json()
    assert data["k"] == 5
    assert len(data["results"]) == 5


def test_api_new_user_genres(client: FlaskClient) -> None:
    payload = {"genres": ["Sci-Fi", "Action"], "top": 5}
    res = client.post("/api/new-user", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert len(data["recommendations"]) == 5


def test_api_new_user_ratings(client: FlaskClient) -> None:
    payload = {"ratings": {"1": 5.0, "2": 4.5}, "top": 5}
    res = client.post("/api/new-user", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert len(data["recommendations"]) == 5


def test_api_export_csv(client: FlaskClient) -> None:
    res = client.get("/api/export?user=1&algo=hybrid&format=csv&top=5")
    assert res.status_code == 200
    assert "text/csv" in res.content_type
    assert b"rank,movieId,title" in res.data


def test_api_export_json(client: FlaskClient) -> None:
    res = client.get("/api/export?user=1&algo=hybrid&format=json&top=5")
    assert res.status_code == 200
    assert "application/json" in res.content_type
    parsed = json.loads(res.data)
    assert isinstance(parsed, list)
    assert len(parsed) == 5
