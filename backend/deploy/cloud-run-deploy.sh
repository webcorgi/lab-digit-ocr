#!/usr/bin/env bash
# ==============================================================================
# Build & Deploy Lab Digit OCR Backend to Google Cloud Run ($0 Free-Tier Settings)
# Enforces:
#   - CPU only (1 vCPU, 1 GiB RAM, NO GPU)
#   - min-instances=0 (scale to zero when idle -> $0/mo)
#   - Image size check (< 500 MB uncompressed)
#
# Usage:
#   ./cloud-run-deploy.sh <GCP_PROJECT_ID> [REGION] [REPO_NAME] [SERVICE_NAME] [ALLOWED_ORIGINS]
# ==============================================================================
set -euo pipefail

PROJECT_ID="${1:?Usage: $0 <GCP_PROJECT_ID> [REGION] [REPO_NAME] [SERVICE_NAME] [ALLOWED_ORIGINS]}"
REGION="${2:-asia-east1}"
REPO_NAME="${3:-lab-digit-ocr}"
SERVICE_NAME="${4:-lab-digit-ocr-api}"
ALLOWED_ORIGINS="${5:-https://lab-digit-ocr.pages.dev,https://*.pages.dev,http://localhost:5173}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${SERVICE_NAME}:latest"

if [[ ! -f "${BACKEND_DIR}/models/recognizer.onnx" ]]; then
  echo "[ERROR] Missing ${BACKEND_DIR}/models/recognizer.onnx."
  echo "Run Stage 1 (training/train_recognizer.py or training/export_parseq_onnx.py) first."
  exit 1
fi

echo "[1/3] Building slim CPU-only Docker image (${IMAGE_URI})..."
docker build -t "${IMAGE_URI}" "${BACKEND_DIR}"

IMAGE_BYTES="$(docker image inspect "${IMAGE_URI}" --format='{{.Size}}')"
IMAGE_MB="$((IMAGE_BYTES / 1024 / 1024))"
echo "      Built image size: ${IMAGE_MB} MB (Limit: < 500 MB)"
if (( IMAGE_MB >= 500 )); then
  echo "[ERROR] Image size ${IMAGE_MB} MB exceeds 0.5 GB free-tier constraint! Aborting deploy."
  exit 1
fi

echo "[2/3] Pushing image to Artifact Registry..."
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
docker push "${IMAGE_URI}"

echo "[3/3] Deploying to Cloud Run (min-instances=0, 1 vCPU, 1 GiB, CPU-only)..."
gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE_URI}" \
  --platform=managed \
  --allow-unauthenticated \
  --min-instances=0 \
  --max-instances=3 \
  --cpu=1 \
  --memory=1Gi \
  --concurrency=10 \
  --timeout=180 \
  --set-env-vars="^@^CONFIDENCE_THRESHOLD=0.95@MAX_UPLOAD_MB=10@MAX_CELLS_PER_IMAGE=800@ALLOWED_ORIGINS=${ALLOWED_ORIGINS}"

echo "[OK] Cloud Run deployment complete."
gcloud run services describe "${SERVICE_NAME}" --project="${PROJECT_ID}" --region="${REGION}" --format='value(status.url)'
