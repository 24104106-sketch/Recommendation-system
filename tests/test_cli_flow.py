"""Integration tests for CLI execution flows."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from cinematch.cli import main


def test_cli_basic_recommendations(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--user", "1", "--algo", "hybrid", "--top", "5"])
    assert code == 0
    captured = capsys.readouterr()
    assert "Top 5 Recommendations for User 1" in captured.out
    assert "Rank" in captured.out
    assert "Title" in captured.out


def test_cli_similar_to(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--similar-to", "Inception", "--top", "3"])
    assert code == 0
    captured = capsys.readouterr()
    assert "Movies similar to 'Inception'" in captured.out


def test_cli_compare(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--user", "1", "--compare", "--top", "3"])
    assert code == 0
    captured = capsys.readouterr()
    assert "Comparing all algorithms" in captured.out
    assert "Algorithm: USER-CF" in captured.out


def test_cli_evaluate(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--evaluate", "--top", "5"])
    assert code == 0
    captured = capsys.readouterr()
    assert "Offline Evaluation Benchmark" in captured.out
    assert "user-cf" in captured.out
    assert "popular" in captured.out


def test_cli_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    export_csv = tmp_path / "test_recs.csv"
    code = main(["--user", "1", "--top", "3", "--export", str(export_csv)])
    assert code == 0
    assert export_csv.is_file()
    content = export_csv.read_text(encoding="utf-8")
    assert "rank,movieId,title" in content


def test_cli_tuning(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--tune"])
    assert code == 0
    captured = capsys.readouterr()
    assert "Best CF Configuration" in captured.out


def test_cli_unknown_movie(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--similar-to", "NonExistentMovie12345"])
    assert code == 1
    captured = capsys.readouterr()
    assert "Movie not found" in captured.err


def test_cli_filters(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["--user", "1", "--genre", "Sci-Fi", "--min-year", "2000", "--top", "3"]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "Top 3 Recommendations" in captured.out


def test_cli_interactive_new_user_genres() -> None:
    # Simulate user entering '1' (genres) and '1, 2'
    with patch("builtins.input", side_effect=["1", "1, 2"]):
        code = main(["--new-user"])
        assert code == 0


def test_cli_interactive_new_user_ratings() -> None:
    # Simulate user entering '2' (sample ratings) and providing star ratings
    with patch("builtins.input", side_effect=["2", "5", "4", "", "", ""]):
        code = main(["--new-user"])
        assert code == 0
