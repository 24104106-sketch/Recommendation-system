# ==============================================================================
# CineMatch Multi-Stage Dockerfile
# Base: python:3.12-slim with non-root user and gunicorn
# ==============================================================================

# Stage 1: Build stage
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --user -r requirements.txt

# Stage 2: Runtime stage
FROM python:3.12-slim AS runner

WORKDIR /app

# Create unprivileged application user
RUN groupadd -g 1001 appgroup && \
    useradd -u 1001 -g appgroup -s /bin/bash -m appuser

# Copy installed Python packages from builder stage
COPY --from=builder /root/.local /home/appuser/.local

# Copy application source, data, web, and configuration
COPY --chown=appuser:appgroup src/ ./src/
COPY --chown=appuser:appgroup web/ ./web/
COPY --chown=appuser:appgroup data/ ./data/
COPY --chown=appuser:appgroup logs/ ./logs/
COPY --chown=appuser:appgroup pyproject.toml ./

ENV PATH="/home/appuser/.local/bin:${PATH}"
ENV PYTHONPATH="/app/src:/app"
ENV FLASK_APP="web.app:app"

# Expose web server port
EXPOSE 5000

# Container healthcheck on /health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

# Switch to unprivileged user
USER appuser

# Run with production WSGI server gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--threads", "4", "web.app:app"]
