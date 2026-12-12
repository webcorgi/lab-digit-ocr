# ==============================================================================
# Lightweight CPU-Only Dockerfile for Google Cloud Run ($0 Free Tier)
# Target total image size: < 0.5 GB (~280-340 MB uncompressed, ~110 MB compressed)
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ORT_DISABLE_ALL_LOGS=1 \
    MODEL_DIR=/app/models \
    ACTIVE_LEARNING_DIR=/tmp/active_learning_data

WORKDIR /app

# Install minimal runtime Python packages without build bloat or pip cache
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && find /usr/local/lib/python3.11/site-packages -type d -name "__pycache__" -exec rm -rf {} + \
    && find /usr/local/lib/python3.11/site-packages -type d -name "tests" -exec rm -rf {} + \
    && rm -rf /root/.cache/pip

# Copy application source and ONNX model artifacts only
COPY app ./app
COPY models ./models

# Run as non-root user for Cloud Run security best practices
RUN useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /tmp/active_learning_data \
    && chown -R appuser:appuser /app /tmp/active_learning_data
USER appuser

EXPOSE 8080

# Single worker keeps RAM comfortably inside Cloud Run 1 GiB free-tier footprint
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
