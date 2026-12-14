# ==============================================================================
# Lightweight CPU-Only Dockerfile for Google Cloud Run ($0 Free Tier)
# Target total image size: < 0.5 GB (~480 MB unpacked, ~135 MB compressed)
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

# Create non-root user first so COPY --chown avoids duplicating the models layer
RUN useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /tmp/active_learning_data \
    && chown -R appuser:appuser /app /tmp/active_learning_data

# Install minimal runtime Python packages without build bloat or pip cache
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && find /usr/local/lib/python3.11/site-packages -type d -name "__pycache__" -exec rm -rf {} + \
    && find /usr/local/lib/python3.11/site-packages -type d -name "tests" -exec rm -rf {} + \
    && rm -rf /root/.cache/pip

# Copy application source and lightweight ONNX models with appuser ownership directly
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser models ./models

USER appuser

EXPOSE 8080

# Single worker keeps RAM comfortably inside Cloud Run 1 GiB free-tier footprint
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
