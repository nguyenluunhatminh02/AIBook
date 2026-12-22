#!/usr/bin/env bash
# Local smoke test against a running server (default: http://localhost:8080)
# Usage: BASE_URL=http://localhost:8080 ./scripts/smoke_test.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8080}"

echo "==> GET ${BASE_URL}/health"
curl -fsS "${BASE_URL}/health"; echo

echo "==> GET ${BASE_URL}/model"
curl -fsS "${BASE_URL}/model"; echo

for TEXT in \
  "I absolutely loved this product, best purchase ever!" \
  "Terrible experience, it broke after two days."; do
  echo "==> POST /predict  text=${TEXT}"
  curl -fsS -X POST "${BASE_URL}/predict" \
    -H 'Content-Type: application/json' \
    -d "$(python3 -c "import json,sys; print(json.dumps({'text': sys.argv[1]}))" "${TEXT}")"
  echo
done

echo "==> All smoke tests passed."
