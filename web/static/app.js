/**
 * CineMatch Web Application Logic
 * Vanilla JS handling UI interactions, API calls, and HTML Canvas charts.
 */

(function () {
  "use strict";

  // State
  let currentUserId = 1;
  let allGenres = [];
  let userRatings = {}; // movie_id -> rating
  let sampleMoviesList = [];

  // Helper: XSS safe escaping
  function escapeHtml(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // DOM Elements
  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const themeIcon = document.getElementById("themeIcon");
  const userSelect = document.getElementById("userSelect");
  const navTabs = document.querySelectorAll(".nav-tab");
  const tabContents = document.querySelectorAll(".tab-content");

  const algoSelect = document.getElementById("algoSelect");
  const genreFilter = document.getElementById("genreFilter");
  const yearMin = document.getElementById("yearMin");
  const minScore = document.getElementById("minScore");
  const diversitySlider = document.getElementById("diversitySlider");
  const diversityVal = document.getElementById("diversityVal");
  const refreshRecsBtn = document.getElementById("refreshRecsBtn");
  const exportCsvBtn = document.getElementById("exportCsvBtn");
  const exportJsonBtn = document.getElementById("exportJsonBtn");
  const queryStats = document.getElementById("queryStats");
  const recsContainer = document.getElementById("recsContainer");

  const compareContainer = document.getElementById("compareContainer");
  const movieSearchInput = document.getElementById("movieSearchInput");
  const searchGenreFilter = document.getElementById("searchGenreFilter");
  const catalogGrid = document.getElementById("catalogGrid");

  const runEvalBtn = document.getElementById("runEvalBtn");
  const evalTableBody = document.getElementById("evalTableBody");
  const evalCanvas = document.getElementById("evalChart");

  const genresPicker = document.getElementById("genresPicker");
  const submitGenresBtn = document.getElementById("submitGenresBtn");
  const sampleRatingsList = document.getElementById("sampleRatingsList");
  const submitSampleRatingsBtn = document.getElementById("submitSampleRatingsBtn");
  const onboardingResults = document.getElementById("onboardingResults");

  const similarModal = document.getElementById("similarModal");
  const modalTitle = document.getElementById("modalTitle");
  const closeModalBtn = document.getElementById("closeModalBtn");
  const similarRecsList = document.getElementById("similarRecsList");

  // Init Theme
  const savedTheme = localStorage.getItem("cinematch_theme") || "dark";
  document.body.setAttribute("data-theme", savedTheme);
  themeIcon.textContent = savedTheme === "dark" ? "☀️" : "🌙";

  themeToggleBtn.addEventListener("click", () => {
    const curTheme = document.body.getAttribute("data-theme");
    const nextTheme = curTheme === "dark" ? "light" : "dark";
    document.body.setAttribute("data-theme", nextTheme);
    localStorage.setItem("cinematch_theme", nextTheme);
    themeIcon.textContent = nextTheme === "dark" ? "☀️" : "🌙";
  });

  // Tab Navigation
  navTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const targetId = tab.getAttribute("data-tab");
      navTabs.forEach((t) => t.classList.remove("active"));
      tabContents.forEach((c) => c.classList.remove("active"));

      tab.classList.add("active");
      const activeContent = document.getElementById(`section-${targetId}`);
      if (activeContent) activeContent.classList.add("active");

      // Tab specific triggers
      if (targetId === "compare") {
        loadComparison();
      } else if (targetId === "ratings") {
        loadCatalog();
      } else if (targetId === "onboarding") {
        initOnboarding();
      }
    });
  });

  // Diversity Slider update
  diversitySlider.addEventListener("input", (e) => {
    diversityVal.textContent = parseFloat(e.target.value).toFixed(2);
  });

  // User Selection change
  userSelect.addEventListener("change", (e) => {
    currentUserId = parseInt(e.target.value, 10);
    loadRecommendations();
    if (document.getElementById("section-compare").classList.contains("active")) {
      loadComparison();
    }
  });

  // Load Users List
  async function loadUsers() {
    try {
      const res = await fetch("/api/users");
      const users = await res.json();
      userSelect.innerHTML = "";
      users.forEach((u) => {
        const opt = document.createElement("option");
        opt.value = u.user_id;
        opt.textContent = `User ${u.user_id} (${u.ratings_count} ratings, avg ${u.mean_rating}★)`;
        userSelect.appendChild(opt);
      });
      if (users.length > 0) {
        currentUserId = users[0].user_id;
      }
    } catch (e) {
      console.error("Failed to load users:", e);
    }
  }

  // Load Movies Metadata & Genres
  async function loadGenresAndMetadata() {
    try {
      const res = await fetch("/api/movies?limit=10");
      const data = await res.json();
      allGenres = data.genres || [];

      // Populate genre dropdowns
      [genreFilter, searchGenreFilter].forEach((sel) => {
        if (!sel) return;
        sel.innerHTML = '<option value="">All Genres</option>';
        allGenres.forEach((g) => {
          const opt = document.createElement("option");
          opt.value = g;
          opt.textContent = g;
          sel.appendChild(opt);
        });
      });
    } catch (e) {
      console.error("Failed to load metadata:", e);
    }
  }

  // Load Recommendations
  async function loadRecommendations() {
    recsContainer.innerHTML = '<div class="loading-spinner">Fetching personalized recommendations...</div>';

    const algo = algoSelect.value;
    const top = 12;
    const diversity = diversitySlider.value;
    const genre = genreFilter.value;
    const minYr = yearMin.value;
    const minSc = minScore.value;

    let url = `/api/recommend?user=${currentUserId}&algo=${algo}&top=${top}&diversity=${diversity}`;
    if (genre) url += `&genre=${encodeURIComponent(genre)}`;
    if (minYr) url += `&min_year=${encodeURIComponent(minYr)}`;
    if (minSc) url += `&min_rating=${encodeURIComponent(minSc)}`;

    try {
      const res = await fetch(url);
      const data = await res.json();

      queryStats.textContent = `Generated ${data.count} recommendations in ${data.elapsed_ms}ms using ${data.algorithm.toUpperCase()}`;

      if (!data.recommendations || data.recommendations.length === 0) {
        recsContainer.innerHTML = '<div class="loading-spinner">No movies found matching these filter criteria. Try adjusting your filters.</div>';
        return;
      }

      renderMovieCards(data.recommendations, recsContainer);
    } catch (e) {
      recsContainer.innerHTML = `<div class="loading-spinner">Error loading recommendations: ${escapeHtml(e.message)}</div>`;
    }
  }

  // Render Movie Cards
  function renderMovieCards(movies, container, allowRating = false) {
    container.innerHTML = "";
    movies.forEach((m) => {
      const card = document.createElement("div");
      card.className = "movie-card";

      const titleEsc = escapeHtml(m.title);
      const yearEsc = m.year ? `(${m.year})` : "";
      const scoreEsc = m.score ? `${parseFloat(m.score).toFixed(1)}★` : "";
      const reasonEsc = m.explanation ? escapeHtml(m.explanation) : "";

      const genrePills = (m.genres || [])
        .map((g) => `<span class="genre-pill">${escapeHtml(g)}</span>`)
        .join("");

      card.innerHTML = `
        <div>
          <div class="card-header">
            <div>
              <div class="card-title">${titleEsc}</div>
              <span class="card-year">${yearEsc}</span>
            </div>
            ${scoreEsc ? `<span class="card-score-badge">${scoreEsc}</span>` : ""}
          </div>
          <div class="card-genres">${genrePills}</div>
          ${reasonEsc ? `<div class="card-explanation">${reasonEsc}</div>` : ""}
        </div>
        <div class="card-footer">
          <div class="star-rating" data-movie-id="${m.movie_id}">
            ${renderStars(userRatings[m.movie_id] || 0)}
          </div>
          <button class="btn btn-secondary icon-btn similar-btn" data-movie-id="${m.movie_id}" title="Find similar movies">
            🔍 Similar
          </button>
        </div>
      `;

      // Star rating click handler
      const starsContainer = card.querySelector(".star-rating");
      starsContainer.querySelectorAll(".star").forEach((s) => {
        s.addEventListener("click", (e) => {
          const ratingVal = parseFloat(e.target.getAttribute("data-val"));
          rateMovie(m.movie_id, ratingVal, starsContainer);
        });
      });

      // Similar movies click handler
      const simBtn = card.querySelector(".similar-btn");
      simBtn.addEventListener("click", () => {
        openSimilarModal(m.movie_id, m.title);
      });

      container.appendChild(card);
    });
  }

  function renderStars(activeRating) {
    let html = "";
    for (let i = 1; i <= 5; i++) {
      const activeClass = i <= Math.round(activeRating) ? "active" : "";
      html += `<span class="star ${activeClass}" data-val="${i}">★</span>`;
    }
    return html;
  }

  // Rate Movie API
  async function rateMovie(movieId, ratingVal, starContainer) {
    try {
      const res = await fetch("/api/rate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_id: currentUserId,
          movie_id: movieId,
          rating: ratingVal,
        }),
      });
      if (res.ok) {
        userRatings[movieId] = ratingVal;
        starContainer.innerHTML = renderStars(ratingVal);
        // Bind stars again
        starContainer.querySelectorAll(".star").forEach((s) => {
          s.addEventListener("click", (e) => {
            const v = parseFloat(e.target.getAttribute("data-val"));
            rateMovie(movieId, v, starContainer);
          });
        });
      }
    } catch (e) {
      console.error("Failed to submit rating:", e);
    }
  }

  // Open Similar Movies Modal
  async function openSimilarModal(movieId, title) {
    modalTitle.textContent = `Movies thematically similar to "${title}"`;
    similarRecsList.innerHTML = '<div class="loading-spinner">Finding similar movies...</div>';
    similarModal.classList.add("active");

    try {
      const res = await fetch(`/api/similar/${movieId}?top=6`);
      const data = await res.json();
      renderMovieCards(data.similar_movies, similarRecsList);
    } catch (e) {
      similarRecsList.innerHTML = `<div class="loading-spinner">Error: ${escapeHtml(e.message)}</div>`;
    }
  }

  closeModalBtn.addEventListener("click", () => {
    similarModal.classList.remove("active");
  });

  window.addEventListener("click", (e) => {
    if (e.target === similarModal) {
      similarModal.classList.remove("active");
    }
  });

  // Compare Algorithms
  async function loadComparison() {
    compareContainer.innerHTML = '<div class="loading-spinner">Comparing algorithms side by side...</div>';
    try {
      const res = await fetch(`/api/compare?user=${currentUserId}&top=5`);
      const data = await res.json();
      compareContainer.innerHTML = "";

      const algoNames = {
        hybrid: "Hybrid (Blended)",
        "user-cf": "User-Based CF",
        "item-cf": "Item-Based CF",
        content: "Content-Based (TF-IDF)",
        popular: "Bayesian Popularity",
      };

      for (const [algoKey, recs] of Object.entries(data.comparison)) {
        const col = document.createElement("div");
        col.className = "compare-column";
        col.innerHTML = `
          <div class="compare-col-header">${escapeHtml(algoNames[algoKey] || algoKey)}</div>
          <div class="compare-col-items">
            ${recs
              .map(
                (r, idx) => `
              <div class="compare-item">
                <div class="compare-item-title">${idx + 1}. ${escapeHtml(r.title)} (${r.year || ""})</div>
                <div class="compare-item-score">Score: ${r.score.toFixed(2)}★ &bull; ${escapeHtml(r.genres[0] || "")}</div>
              </div>
            `
              )
              .join("")}
          </div>
        `;
        compareContainer.appendChild(col);
      }
    } catch (e) {
      compareContainer.innerHTML = `<div class="loading-spinner">Error loading comparison: ${escapeHtml(e.message)}</div>`;
    }
  }

  // Load Catalog for Rating
  async function loadCatalog() {
    catalogGrid.innerHTML = '<div class="loading-spinner">Loading catalog...</div>';
    const q = movieSearchInput.value.trim();
    const g = searchGenreFilter.value;

    let url = `/api/movies?limit=65`;
    if (q) url += `&query=${encodeURIComponent(q)}`;
    if (g) url += `&genre=${encodeURIComponent(g)}`;

    try {
      const res = await fetch(url);
      const data = await res.json();
      renderMovieCards(data.movies, catalogGrid, true);
    } catch (e) {
      catalogGrid.innerHTML = `<div class="loading-spinner">Error loading catalog: ${escapeHtml(e.message)}</div>`;
    }
  }

  movieSearchInput.addEventListener("input", debounce(loadCatalog, 300));
  searchGenreFilter.addEventListener("change", loadCatalog);

  function debounce(fn, ms) {
    let timeout;
    return (...args) => {
      clearTimeout(timeout);
      timeout = setTimeout(() => fn(...args), ms);
    };
  }

  // Run Evaluation & Draw Canvas Bar Chart
  runEvalBtn.addEventListener("click", loadEvaluation);

  async function loadEvaluation() {
    evalTableBody.innerHTML = '<tr><td colspan="7" style="text-align:center;">Running offline evaluation on 80/20 train/test split...</td></tr>';
    try {
      const res = await fetch("/api/evaluate?k=10");
      const data = await res.json();
      const results = data.results;

      // Fill table
      evalTableBody.innerHTML = "";
      results.forEach((r) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><strong>${escapeHtml(r.algorithm)}</strong></td>
          <td>${r.rmse.toFixed(4)}</td>
          <td>${r.mae.toFixed(4)}</td>
          <td>${r.precision_at_k.toFixed(4)}</td>
          <td>${r.recall_at_k.toFixed(4)}</td>
          <td>${r.ndcg_at_k.toFixed(4)}</td>
          <td>${(r.catalog_coverage * 100).toFixed(1)}%</td>
        `;
        evalTableBody.appendChild(tr);
      });

      // Draw Pure HTML5 Canvas Bar Chart
      drawBarChart(evalCanvas, results);
    } catch (e) {
      evalTableBody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:red;">Evaluation error: ${escapeHtml(e.message)}</td></tr>`;
    }
  }

  function drawBarChart(canvas, results) {
    const ctx = canvas.getContext("2d");
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);

    const padding = { top: 40, right: 30, bottom: 60, left: 60 };
    const chartWidth = width - padding.left - padding.right;
    const chartHeight = height - padding.top - padding.bottom;

    // Draw axes
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padding.left, padding.top);
    ctx.lineTo(padding.left, height - padding.bottom);
    ctx.lineTo(width - padding.right, height - padding.bottom);
    ctx.stroke();

    // Metric to chart: Precision@10 and Recall@10
    const algos = results.map((r) => r.algorithm);
    const n = algos.length;
    const groupWidth = chartWidth / n;
    const barWidth = groupWidth * 0.35;

    // Y axis labels (0 to 1.0)
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "right";
    for (let yVal = 0.0; yVal <= 1.0; yVal += 0.2) {
      const yPos = height - padding.bottom - yVal * chartHeight;
      ctx.fillText(yVal.toFixed(1), padding.left - 8, yPos + 4);
      ctx.strokeStyle = "#334155";
      ctx.beginPath();
      ctx.moveTo(padding.left, yPos);
      ctx.lineTo(width - padding.right, yPos);
      ctx.stroke();
    }

    // Legend
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(width - 240, 15, 12, 12);
    ctx.fillStyle = "#f8fafc";
    ctx.textAlign = "left";
    ctx.fillText("Precision@10", width - 220, 25);

    ctx.fillStyle = "#f59e0b";
    ctx.fillRect(width - 120, 15, 12, 12);
    ctx.fillStyle = "#f8fafc";
    ctx.fillText("NDCG@10", width - 100, 25);

    // Draw bars
    results.forEach((r, idx) => {
      const groupX = padding.left + idx * groupWidth;

      // Precision bar
      const pHeight = r.precision_at_k * chartHeight;
      const pY = height - padding.bottom - pHeight;
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(groupX + groupWidth * 0.1, pY, barWidth, pHeight);

      // Value label
      ctx.fillStyle = "#ffffff";
      ctx.font = "10px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(r.precision_at_k.toFixed(2), groupX + groupWidth * 0.1 + barWidth / 2, pY - 5);

      // NDCG bar
      const nHeight = r.ndcg_at_k * chartHeight;
      const nY = height - padding.bottom - nHeight;
      ctx.fillStyle = "#f59e0b";
      ctx.fillRect(groupX + groupWidth * 0.1 + barWidth + 4, nY, barWidth, nHeight);

      // Value label
      ctx.fillText(r.ndcg_at_k.toFixed(2), groupX + groupWidth * 0.1 + barWidth + 4 + barWidth / 2, nY - 5);

      // X axis label
      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px sans-serif";
      ctx.fillText(r.algorithm, groupX + groupWidth * 0.5, height - padding.bottom + 20);
    });
  }

  // Onboarding Setup
  let selectedOnboardingGenres = new Set();
  let onboardingRatings = {};

  async function initOnboarding() {
    // Populate genre tags
    if (genresPicker.children.length === 0) {
      allGenres.forEach((g) => {
        const tag = document.createElement("div");
        tag.className = "genre-pick-tag";
        tag.textContent = g;
        tag.addEventListener("click", () => {
          if (selectedOnboardingGenres.has(g)) {
            selectedOnboardingGenres.delete(g);
            tag.classList.remove("selected");
          } else {
            selectedOnboardingGenres.add(g);
            tag.classList.add("selected");
          }
        });
        genresPicker.appendChild(tag);
      });
    }

    // Populate sample movies
    if (sampleRatingsList.children.length === 0) {
      try {
        const res = await fetch("/api/movies?limit=5");
        const data = await res.json();
        sampleMoviesList = data.movies;
        sampleRatingsList.innerHTML = "";
        sampleMoviesList.forEach((m) => {
          const row = document.createElement("div");
          row.className = "sample-movie-row";
          row.innerHTML = `
            <span><strong>${escapeHtml(m.title)}</strong> (${escapeHtml(m.genres.slice(0, 2).join(", "))})</span>
            <div class="star-rating" data-sample-mid="${m.movie_id}">
              ${renderStars(0)}
            </div>
          `;
          row.querySelectorAll(".star").forEach((s) => {
            s.addEventListener("click", (e) => {
              const val = parseFloat(e.target.getAttribute("data-val"));
              onboardingRatings[m.movie_id] = val;
              const ratingElem = row.querySelector(".star-rating");
              ratingElem.innerHTML = renderStars(val);
              ratingElem.querySelectorAll(".star").forEach((st) => {
                st.addEventListener("click", (ev) => {
                  const v2 = parseFloat(ev.target.getAttribute("data-val"));
                  onboardingRatings[m.movie_id] = v2;
                  ratingElem.innerHTML = renderStars(v2);
                });
              });
            });
          });
          sampleRatingsList.appendChild(row);
        });
      } catch (e) {
        console.error("Failed to load sample movies:", e);
      }
    }
  }

  submitGenresBtn.addEventListener("click", async () => {
    if (selectedOnboardingGenres.size === 0) {
      alert("Please select at least one genre!");
      return;
    }
    onboardingResults.innerHTML = '<div class="loading-spinner">Generating cold-start recommendations...</div>';
    try {
      const res = await fetch("/api/new-user", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ genres: Array.from(selectedOnboardingGenres), top: 8 }),
      });
      const data = await res.json();
      renderMovieCards(data.recommendations, onboardingResults);
    } catch (e) {
      onboardingResults.innerHTML = `<div class="loading-spinner">Error: ${escapeHtml(e.message)}</div>`;
    }
  });

  submitSampleRatingsBtn.addEventListener("click", async () => {
    if (Object.keys(onboardingRatings).length === 0) {
      alert("Please rate at least one movie!");
      return;
    }
    onboardingResults.innerHTML = '<div class="loading-spinner">Generating personalized recommendations...</div>';
    try {
      const res = await fetch("/api/new-user", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ratings: onboardingRatings, top: 8 }),
      });
      const data = await res.json();
      renderMovieCards(data.recommendations, onboardingResults);
    } catch (e) {
      onboardingResults.innerHTML = `<div class="loading-spinner">Error: ${escapeHtml(e.message)}</div>`;
    }
  });

  // Export buttons
  exportCsvBtn.addEventListener("click", () => {
    const algo = algoSelect.value;
    window.location.href = `/api/export?user=${currentUserId}&algo=${algo}&format=csv`;
  });

  exportJsonBtn.addEventListener("click", () => {
    const algo = algoSelect.value;
    window.location.href = `/api/export?user=${currentUserId}&algo=${algo}&format=json`;
  });

  refreshRecsBtn.addEventListener("click", loadRecommendations);
  algoSelect.addEventListener("change", loadRecommendations);
  genreFilter.addEventListener("change", loadRecommendations);

  // Initialize
  async function init() {
    await loadGenresAndMetadata();
    await loadUsers();
    await loadRecommendations();
  }

  init();
})();
