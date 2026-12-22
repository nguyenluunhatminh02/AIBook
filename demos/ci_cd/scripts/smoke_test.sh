#!/usr/bin/env bash
# =============================================================================
# smoke_test.sh <base_url> [timeout_seconds]
# Polls /health until it returns 200, or fails. Used as the post-deploy gate
# that triggers rollback when the new version is broken.
# =============================================================================
set -euo pipefail

BASE_URL="${1:?usage: smoke_test.sh <base_url> [timeout_seconds]}"
TIMEOUT="${2:-60}"
DEADLINE=$(( $(date +%s) + TIMEOUT ))

echo "==> Smoke testing $BASE_URL (timeout=${TIMEOUT}s)"

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if curl -fsS --max-time 3 "$BASE_URL/health" >/tmp/smoke.json 2>/dev/null; then
    BODY="$(cat /tmp/smoke.json)"
    echo "==> PASS: $BODY"
    # Extra sanity: root endpoint must report ok
    ROOT="$(curl -fsS --max-time 3 "$BASE_URL/")" || true
    echo "==> Root: $ROOT"
    echo "$ROOT" | grep -q '"status": *"ok"\|"status":"ok"' \
      && { echo "==> SMOKE TEST PASSED"; exit 0; }
  fi
  echo "    ... not ready yet, retrying in 3s"
  sleep 3
done

echo "==> SMOKE TEST FAILED after ${TIMEOUT}s" >&2
exit 1
