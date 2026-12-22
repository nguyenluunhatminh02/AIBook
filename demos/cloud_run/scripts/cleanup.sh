#!/usr/bin/env bash
# Tear down everything this demo created on Google Cloud.
# Usage:
#   export GCP_PROJECT_ID=my-project
#   ./scripts/cleanup.sh
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-sentiment-api}"
REPO="${AR_REPO:-cloud-run-demo}"

echo "==> Deleting Cloud Run service '${SERVICE}' in ${REGION}..."
gcloud run services delete "${SERVICE}" \
  --region "${REGION}" --project "${PROJECT_ID}" --quiet 2>/dev/null \
  || echo "    (service not found, skipping)"

echo "==> Deleting Artifact Registry repo '${REPO}' in ${REGION}..."
gcloud artifacts repositories delete "${REPO}" \
  --location "${REGION}" --project "${PROJECT_ID}" --quiet 2>/dev/null \
  || echo "    (repo not found, skipping)"

echo "==> Done. Verify with:"
echo "    gcloud run services list --project ${PROJECT_ID}"
echo "    gcloud artifacts repositories list --project ${PROJECT_ID} --location ${REGION}"
