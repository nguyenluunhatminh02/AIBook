#!/usr/bin/env bash
# One-shot local deploy to Google Cloud Run (no CI needed).
# Usage:
#   export GCP_PROJECT_ID=my-project
#   ./deploy.sh                 # us-central1, public, scale-to-zero
#   REGION=europe-west1 ./deploy.sh
set -euo pipefail

cd "$(dirname "$0")"

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID (gcloud config get-value project)}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-sentiment-api}"
REPO="${AR_REPO:-cloud-run-demo}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:$(date +%Y%m%d-%H%M%S)"

echo "==> Project : ${PROJECT_ID}"
echo "==> Region  : ${REGION}"
echo "==> Image   : ${IMAGE}"

# 1. Enable APIs (idempotent)
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  --project "${PROJECT_ID}"

# 2. Create Artifact Registry repo if missing
gcloud artifacts repositories describe "${REPO}" \
  --location "${REGION}" --project "${PROJECT_ID}" >/dev/null 2>&1 \
  || gcloud artifacts repositories create "${REPO}" \
       --repository-format docker --location "${REGION}" \
       --project "${PROJECT_ID}"

# 3. Auth Docker to Artifact Registry
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet

# 4. Build + push (Cloud Build alternative: gcloud builds submit --tag "$IMAGE")
docker build -t "${IMAGE}" .
docker push "${IMAGE}"

# 5. Deploy to Cloud Run (scale-to-zero, public, cheap)
gcloud run deploy "${SERVICE}" \
  --image "${IMAGE}" \
  --region "${REGION}" \
  --project "${PROJECT_ID}" \
  --allow-unauthenticated \
  --min-instances 0 \
  --max-instances 3 \
  --memory 512Mi \
  --cpu 1 \
  --port 8080

URL=$(gcloud run services describe "${SERVICE}" \
  --region "${REGION}" --project "${PROJECT_ID}" \
  --format 'value(status.url)')

echo ""
echo "==> Deployed: ${URL}"
echo "==> Smoke test:"
curl -fsS "${URL}/health" && echo
curl -fsS -X POST "${URL}/predict" \
  -H 'Content-Type: application/json' \
  -d '{"text":"I loved this product, works perfectly!"}' && echo
