# CineMatch 🎬

[![CI Pipeline](https://github.com/your-username/cinematch/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/cinematch/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-92%25-brightgreen.svg)](https://github.com/your-username/cinematch)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Note**: Replace `your-username` in the badge URLs above with your actual GitHub username.

A production-quality movie recommendation system implemented with **pure standard library Python** (no NumPy, pandas, or scikit-learn). All recommendation algorithms, vector operations, term weighting, and similarity metrics are written from scratch. Includes an interactive CLI, a responsive Flask web dashboard, automated offline evaluation benchmarks, and containerization.

---

## Architecture Overview

```
                      +-----------------------------+
                      |         Data Layer          |
                      |  data/movies.csv (65 items) |
                      |  data/ratings.csv (1.3k+)   |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |       Dataset Engine        |
                      |  - In-memory indexing       |
                      |  - MovieLens loader         |
                      |  - Train/Test Per-User Split|
                      +--------------+--------------+
                                     |
         +---------------------------+---------------------------+
         |                           |                           |
         v                           v                           v
+------------------+       +-------------------+       +--------------------+
| Collaborative    |       |   Content-Based   |       | Popularity Baseline|
| Filtering (CF)   |       |  Filtering (CB)   |       |  (Bayesian IMDB)   |
| - User-Based CF  |       | - TF-IDF Vectorizer|      | - Prior weighted   |
| - Item-Based CF  |       | - Cosine Similarity|     | - Cold-start anchor|
| - Mean centering |       | - User Profile Agg |      +---------+----------+
+--------+---------+       +---------+---------+                 |
         |                           |                           |
         +---------------------------+---------------------------+
                                     |
                                     v
                      +-----------------------------+
                      |      Hybrid Recommender     |
                      |  Score = a*CF + (1-a)*CB    |
                      |  Graceful Cold Fallbacks    |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |    Diversity Control (MMR)  |
                      |  ArgMax [λ*Rel - (1-λ)*Sim] |
                      +--------------+--------------+
                                     |
               +---------------------+---------------------+
               |                                           |
               v                                           v
+------------------------------+            +------------------------------+
|     Command-Line Interface   |            |       Flask Web Dashboard    |
|   (cinematch CLI / argparse) |            |   (REST APIs & Canvas UI)    |
+------------------------------+            +------------------------------+
```

---

## Features

- **Standard Library Core**: All linear algebra, statistical metrics, TF-IDF calculation, and nearest-neighbor lookups run on pure Python 3.10+.
- **User-Based Collaborative Filtering**: Identifies the $k$ most correlated peers using Pearson correlation or Cosine similarity and predicts ratings via mean-centered weighted averages.
- **Item-Based Collaborative Filtering**: Measures item-to-item relatedness using Adjusted Cosine similarity to eliminate user rating scale biases.
- **Content-Based Filtering**: Implements full TF-IDF tokenization, smooth IDF calculation ($IDF(t) = \ln\frac{1+N}{1+DF} + 1$), and unit-norm cosine matching over genres, keywords, titles, and plot summaries.
- **Weighted Hybrid Model**: Combines collaborative and content predictions with configurable $\alpha$ balancing weights and fallback cascades for sparse ratings.
- **Bayesian Popularity Baseline**: IMDB-style Bayesian average balancing sample size against catalog global means.
- **Cold-Start Onboarding**:
  - New users pick favorite genres or rate a 5-movie seed set.
  - New unrated catalog items are matched to existing user profiles via TF-IDF cosine similarity.
- **Explainability**: Every recommendation includes a human-readable reason (e.g. *"Liked by viewers with similar tastes (User 3, User 7)"*, *"Because you rated 'Inception' 5.0★"*).
- **Maximal Marginal Relevance (MMR) Diversity**: Re-ranks candidates with an adjustable diversity trade-off slider $\lambda \in [0.1, 1.0]$ to prevent genre redundancy.
- **Offline Evaluation Suite**: Computes RMSE, MAE, Precision@K, Recall@K, NDCG@K, and Catalog Coverage on a leak-free 80/20 train/test split.
- **Flask Web UI**: Responsive dark/light theme, interactive star rating widget, algorithm comparison columns, and custom HTML5 Canvas bar charts.

---

## Worked Numeric Example

### 1. Adjusted Cosine Similarity (Item-Based CF)

Given two movies $i_1$ (Inception) and $i_2$ (The Matrix) rated by users $u_1$ and $u_2$:
- $u_1$ rates $i_1 = 5.0$, $i_2 = 4.0$ (User 1 overall average $\bar{r}_{u1} = 3.0$)
- $u_2$ rates $i_1 = 1.0$, $i_2 = 2.0$ (User 2 overall average $\bar{r}_{u2} = 3.0$)

Mean-centered differences:
$$\Delta_{u1, i1} = 5.0 - 3.0 = +2.0, \quad \Delta_{u1, i2} = 4.0 - 3.0 = +1.0$$
$$\Delta_{u2, i1} = 1.0 - 3.0 = -2.0, \quad \Delta_{u2, i2} = 2.0 - 3.0 = -1.0$$

Numerator:
$$\sum ( \Delta_{u, i1} \times \Delta_{u, i2} ) = (2.0 \times 1.0) + (-2.0 \times -1.0) = 2.0 + 2.0 = 4.0$$

Denominator:
$$\sqrt{(2.0^2 + (-2.0)^2)} \times \sqrt{(1.0^2 + (-1.0)^2)} = \sqrt{8.0} \times \sqrt{2.0} = \sqrt{16.0} = 4.0$$

Similarity:
$$\text{Sim}(i_1, i_2) = \frac{4.0}{4.0} = 1.0$$

### 2. Rating Prediction

Active user $u_3$ rated $i_1 = 5.0$, and we want to predict their rating for $i_2$:
$$\hat{r}_{u3, i2} = \frac{\text{Sim}(i_2, i_1) \times r_{u3, i1}}{|\text{Sim}(i_2, i_1)|} = \frac{1.0 \times 5.0}{1.0} = 5.0\text{ stars}$$

---

## Offline Evaluation Benchmark

Evaluated on the bundled reproducible dataset (65 movies, 45 users, 1,358 ratings) using an 80/20 per-user train/test split ($K=10$, relevance threshold $\ge 3.5\text{★}$):

| Algorithm | RMSE (lower is better) | MAE (lower is better) | Precision@10 | Recall@10 | NDCG@10 | Catalog Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Item-Based CF** | **0.7441** | **0.5888** | **0.2455** | **0.6072** | **0.4770** | **100.0%** |
| **Hybrid** | 1.4013 | 1.2495 | 0.2250 | 0.5576 | 0.4385 | 93.8% |
| **Content-Based** | 2.4127 | 2.2576 | 0.2136 | 0.5273 | 0.4548 | 92.3% |
| **User-Based CF** | 0.8820 | 0.7030 | 0.1614 | 0.3951 | 0.3315 | 76.9% |
| **Bayesian Popularity** | 1.0214 | 0.8286 | 0.1318 | 0.3405 | 0.2369 | 32.3% |

*Key finding: Every personalized algorithm significantly outperforms the popularity baseline on Precision@10 and NDCG@10.*

---

## Dataset Description

The bundled dataset is located in `data/`:
- `data/movies.csv`: 65 movies with `movieId,title,year,genres,description,tags`.
- `data/ratings.csv`: 1,358 ratings (1.0 to 5.0 stars) across 45 users generated with reproducible seeds (`scripts/generate_data.py`).
- Realistic taste clusters are embedded:
  1. **Sci-Fi & Action fans**: high ratings for Inception, Matrix, Interstellar, Terminator.
  2. **Romance & Drama fans**: high ratings for Titanic, La La Land, The Notebook, Before Sunrise.
  3. **Horror & Thriller fans**: high ratings for The Shining, Psycho, Get Out, Silence of the Lambs.
  4. **Animation & Fantasy fans**: high ratings for Spirited Away, Toy Story, Lord of the Rings.
  5. **Crime & Cult Comedy fans**: high ratings for Pulp Fiction, The Big Lebowski, Goodfellas.
  6. **Cinephiles**: varied ratings across acclaimed classics.
- **MovieLens Support**: Supports standard MovieLens `ml-latest-small` datasets via `--dataset <path>`.

To re-generate the dataset:
```bash
python scripts/generate_data.py
```

---

## Installation

### Prerequisites
- Python 3.10+
- pip

```bash
git clone https://github.com/your-username/cinematch.git
cd cinematch

python -m venv .venv
# On Windows
.venv\Scripts\activate
# On Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

---

## Running the CLI

```bash
# Get top 5 recommendations for User 1 using Hybrid model
python -m cinematch.cli --user 1 --top 5

# Use different algorithms (user-cf, item-cf, content, hybrid, popular)
python -m cinematch.cli --user 1 --algo user-cf --top 5
python -m cinematch.cli --user 1 --algo item-cf --top 5
python -m cinematch.cli --user 1 --algo content --top 5

# Find content-wise similar movies to a specific title
python -m cinematch.cli --similar-to "Inception" --top 5

# Compare all algorithms side by side for a user
python -m cinematch.cli --user 1 --compare --top 3

# Apply filters (genre, release year, minimum predicted rating)
python -m cinematch.cli --user 1 --genre "Sci-Fi" --min-year 2000 --min-rating 4.0

# Diversity re-ranking using MMR (0.1 = max diversity, 1.0 = pure relevance)
python -m cinematch.cli --user 1 --diversity 0.5 --top 5

# Run offline evaluation benchmark
python -m cinematch.cli --evaluate

# Run collaborative filtering hyperparameter tuning
python -m cinematch.cli --tune

# Interactive cold-start onboarding for a new user
python -m cinematch.cli --new-user

# Export recommendations to CSV or JSON
python -m cinematch.cli --user 1 --export recommendations.csv
python -m cinematch.cli --user 1 --export recommendations.json
```

### Example CLI Output
```
=== Top 5 Recommendations for User 1 [HYBRID] (computed in 7.7ms) ===
+------+-------------------------------------+------+----------------------+-------+-----------------------------------------------+
| Rank | Title                               | Year | Genres               | Score | Reason                                        |
+------+-------------------------------------+------+----------------------+-------+-----------------------------------------------+
| 1    | Toy Story 2                         | 1999 | Animation, Adventure | 2.91★ | Blended: 50% similar viewers (4.0★) + 50% con |
| 2    | Back to the Future                  | 1985 | Adventure, Comedy    | 2.88★ | Blended: 50% similar viewers (3.9★) + 50% con |
| 3    | Eternal Sunshine of the Spotless Mi | 2004 | Drama, Romance       | 2.80★ | Blended: 50% similar viewers (4.2★) + 50% con |
| 4    | Fight Club                          | 1999 | Drama                | 2.77★ | Blended: 50% similar viewers (4.4★) + 50% con |
| 5    | The Lord of the Rings: The Two Towe | 2002 | Action, Adventure    | 2.75★ | Blended: 50% similar viewers (3.8★) + 50% con |
+------+-------------------------------------+------+----------------------+-------+-----------------------------------------------+
```

---

## Running the Web UI

```bash
python web/app.py
```
Open [http://localhost:5000](http://localhost:5000) in your web browser.

### Web UI Features
- **Recommendations Tab**: Browse personalized recommendations with star ratings, match explanations, genre pills, and an MMR diversity slider.
- **Compare Tab**: Side-by-side columns comparing User-CF, Item-CF, Content-Based, Hybrid, and Popularity rankings.
- **Rate Movies Tab**: Search catalog movies, filter by genre, and click star ratings to instantly update user taste profile.
- **Evaluation Tab**: Visual HTML5 Canvas bar chart and metrics table displaying Precision@10, Recall@10, NDCG@10, and RMSE.
- **Cold-Start Tab**: Interactive onboarding flow for new users picking favorite genres or rating sample movies.
- **Theme Switcher**: Instant light/dark mode toggle.

### REST API Endpoints
- `GET /health` - Healthcheck endpoint.
- `GET /api/users` - List all users and summary statistics.
- `GET /api/movies?query=&genre=&limit=` - Search catalog.
- `GET /api/recommend?user=1&algo=hybrid&top=10&diversity=0.8` - Fetch recommendations.
- `GET /api/similar/<movie_id>` - Content-similar movies.
- `POST /api/rate` - Submit or update rating (`{"user_id": 1, "movie_id": 2, "rating": 5.0}`).
- `GET /api/compare?user=1&top=5` - Compare all algorithms.
- `GET /api/evaluate?k=10` - Offline evaluation benchmarks.
- `POST /api/new-user` - Cold-start recommendations by genres or seed ratings.
- `GET /api/export?user=1&algo=hybrid&format=csv` - Download recommendations.

---

## Running with Docker

### Using Docker Compose
```bash
docker compose up --build
```
Access the application at [http://localhost:5000](http://localhost:5000).

### Using Docker CLI
```bash
# Build multi-stage image
docker build -t cinematch:latest .

# Run container with unprivileged user on port 5000
docker run -p 5000:5000 cinematch:latest
```

---

## Testing & Quality Assurance

```bash
# Run pytest with code coverage (enforces 90%+ threshold)
pytest

# Run Ruff linter
ruff check .

# Run Ruff format check
ruff format --check .

# Run MyPy strict type checker
mypy src
```

---

## Design Decisions

1. **Zero External Machine Learning Dependencies**:
   Implemented vector similarity, TF-IDF, mean-centering, and evaluation metrics using Python's standard library (`math`, `collections`, `re`, `csv`, `json`). This eliminates heavy C-extension dependencies, simplifies deployment, and keeps runtime overhead minimal.
2. **Deterministic Output & Reproducibility**:
   All random operations use fixed seeds, and tie-breaking explicitly sorts by `movie_id` to guarantee deterministic outputs across platforms.
3. **Separation of Concerns**:
   The recommendation core (`cinematch/`) is completely decoupled from I/O and web frameworks, ensuring the same business logic powers both the CLI and Flask API.
4. **Resilient Cold-Start Fallbacks**:
   When user interaction history is sparse, the hybrid engine smoothly falls back from CF to Content-Based, and ultimately to Bayesian Popularity.

---

## Limitations and Future Improvements

- **Sparsity & Scalability**: Memory-based collaborative filtering scales with $O(|U| \times |I|)$. For larger catalogs (1M+ ratings), matrix factorization (Alternating Least Squares, SVD) or approximate nearest neighbors (HNSW) would offer superior scalability.
- **Implicit Feedback**: CineMatch currently operates on explicit 1-5 star ratings. Incorporating implicit interaction signals (clicks, watch time, completion rate) using Bayesian Personalized Ranking (BPR) would better capture real-world user engagement.
- **Deep Learning Embeddings**: Utilizing two-tower neural architectures (query tower and candidate tower) could combine multimodal metadata (posters, trailer video audio) with behavioral embeddings.
- **Filter Bubble & Serendipity**: While MMR provides diversity re-ranking, exploration-exploitation algorithms (e.g. contextual bandits) could further improve discovery of non-obvious recommendations.

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.
