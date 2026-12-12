#!/usr/bin/env bash
# ==============================================================================
# One-Time GCP Setup for $0/month Cloud Run + Artifact Registry (< 0.5 GB Limit)
# Usage:
#   ./setup-gcp-free-tier.sh <GCP_PROJECT_ID> [REGION] [REPO_NAME]
# Example:
#   ./setup-gcp-free-tier.sh my-lab-ocr-project asia-northeast3 lab-digit-ocr
# ==============================================================================
set -euo pipefail

PROJECT_ID="${1:?Usage: $0 <GCP_PROJECT_ID> [REGION] [REPO_NAME]}"
REGION="${2:-asia-northeast3}"
REPO_NAME="${3:-lab-digit-ocr}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/4] Setting active GCP project: ${PROJECT_ID}"
gcloud config set project "${PROJECT_ID}"

echo "[2/4] Enabling Cloud Run, Artifact Registry, and Cloud Build APIs..."
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com

echo "[3/4] Creating Artifact Registry Docker repository (${REGION}/${REPO_NAME})..."
if ! gcloud artifacts repositories describe "${REPO_NAME}" --location="${REGION}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${REPO_NAME}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="Lab Digit OCR CPU-only ONNX backend (<0.5 GB free tier)"
else
  echo "  Repository already exists; skipping create."
fi

echo "[4/4] Applying Cleanup Policy (Keep ONLY 1 most recent image version -> stay under 0.5 GB free limit)..."
gcloud artifacts repositories set-cleanup-policies "${REPO_NAME}" \
  --location="${REGION}" \
  --policy="${SCRIPT_DIR}/artifact-cleanup-policy.json"

echo "[OK] Free-tier GCP infrastructure ready."
echo "Next: place recognizer.onnx (+ optional detector.onnx) into backend/models/ and run:"
echo "  ./cloud-run-deploy.sh ${PROJECT_ID} ${REGION} ${REPO_NAME}"
