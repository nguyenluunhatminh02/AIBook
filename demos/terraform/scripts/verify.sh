#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# verify.sh — local (offline) verification of the terraform_hello demo.
#
# Runs: terraform fmt -check, terraform init -backend=false, terraform validate.
#
# Usage:
#   ./scripts/verify.sh
#   TERRAFORM_BIN=/path/to/terraform ./scripts/verify.sh
# -----------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

TF="${TERRAFORM_BIN:-terraform}"
if ! command -v "$TF" >/dev/null 2>&1; then
  echo "ERROR: terraform not found on PATH. Install it first:" >&2
  echo "  https://developer.hashicorp.com/terraform/install" >&2
  exit 1
fi

echo "==> terraform version"
"$TF" version

echo
echo "==> terraform fmt -check"
"$TF" fmt -check -recursive -diff
echo "OK: all files formatted"

echo
echo "==> terraform init -backend=false"
"$TF" init -backend=false -input=false

echo
echo "==> terraform validate"
"$TF" validate

echo
echo "ALL LOCAL CHECKS PASSED (fmt + init + validate)."
echo "Next: set real GCP credentials, copy terraform.tfvars.example, then run:"
echo "  ./scripts/deploy.sh apply   (see README.md)"
