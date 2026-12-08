# ============================================
# SVEL - Production Dockerfile
# ============================================
# Build from repository root:
#   docker build -f backend/Dockerfile -t svel:latest .

# Stage 1: Build dependencies
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy core requirements first for layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Stage 2: Production image
FROM python:3.11-slim AS production

WORKDIR /app

# Install minimal runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash svel && \
    mkdir -p /app/data /app/logs && \
    chown -R svel:svel /app

# Copy application code (excluding files in .dockerignore)
COPY --chown=svel:svel . .

# Ensure .env is NOT present in the container and install local svel package if built from repo root
RUN rm -f .env .env.* && \
    if [ -f pyproject.toml ]; then pip install --no-cache-dir --no-deps --no-build-isolation .; fi

# Switch to non-root user
USER svel

# Environment variables with production defaults
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SVEL_LOG_LEVEL=INFO

# Set entrypoint to SVEL CLI (falls back cleanly if built from backend/)
ENTRYPOINT ["python", "-m", "svel"]
CMD ["--help"]
