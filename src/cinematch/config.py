"""Configuration constants and defaults for CineMatch."""

from __future__ import annotations

from pathlib import Path

# Algorithm Defaults
DEFAULT_K: int = 10
DEFAULT_ALPHA: float = 0.5
DEFAULT_TOP_N: int = 10
DEFAULT_SIMILARITY: str = "cosine"
DEFAULT_DIVERSITY_LAMBDA: float = 0.8

# Rating bounds
MIN_RATING: float = 1.0
MAX_RATING: float = 5.0
RELEVANCE_THRESHOLD: float = 3.5

# Popularity / Bayesian formula constants
BAYESIAN_M: int = 5  # Minimum votes required to be considered

# Seed for deterministic runs
DEFAULT_SEED: int = 42

# Paths
PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
DEFAULT_MOVIES_CSV = DATA_DIR / "movies.csv"
DEFAULT_RATINGS_CSV = DATA_DIR / "ratings.csv"
