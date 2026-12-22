#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# deploy.sh — full lifecycle helper: init -> plan -> apply -> verify -> destroy
#
# Requires real GCP credentials (ADC). See README.md "Prerequisites".
#
# Usage:
#   PROJECT_ID=my-project ./scripts/deploy.sh apply     # init + plan + apply + read hello.txt
#   PROJECT_ID=my-project ./scripts/deploy.sh destroy   # tear everything down
# -----------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

TF="${TERRAFORM_BIN:-terraform}"
PROJECT_ID="${PROJECT_ID:-}"

usage() { grep '^# ' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

[ $# -ge 1 ] || usage

case "$1" in
  apply)
    [ -n "$PROJECT_ID" ] || { echo "ERROR: set PROJECT_ID (e.g. PROJECT_ID=my-project $0 apply)"; exit 1; }
    "$TF" init -input=false
    "$TF" plan -input=false -var "project_id=${PROJECT_ID}" -out=tfplan
    "$TF" apply -input=false tfplan
    echo
    echo "==> Outputs:"
    "$TF" output
    echo
    echo "==> Reading hello.txt back from the bucket:"
    if command -v gcloud >/dev/null 2>&1; then
      gcloud storage cat "gs://$("$TF" output -raw bucket_name)/hello.txt"
    else
      echo "gcloud not found — open the bucket_url output above, or install gcloud."
    fi
    ;;
  destroy)
    [ -n "$PROJECT_ID" ] || { echo "ERROR: set PROJECT_ID (e.g. PROJECT_ID=my-project $0 destroy)"; exit 1; }
    "$TF" destroy -input=false -auto-approve -var "project_id=${PROJECT_ID}"
    echo "Destroyed. Local state is now empty; you may delete .terraform/ and *.tfstate if desired."
    ;;
  *)
    usage
    ;;
esac
