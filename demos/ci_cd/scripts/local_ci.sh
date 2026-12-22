#!/usr/bin/env bash
# =============================================================================
# local_ci.sh - runs the exact same 4 pipeline stages as GitHub Actions,
# but entirely on your machine. This is how the demo is "tested locally"
# without needing a GitHub account or a cluster.
#
#   Stage 1: lint   (ruff check + ruff format --check)
#   Stage 2: test   (pytest with coverage gate)
#   Stage 3: build  (docker build, skipped automatically if no docker)
#   Stage 4: deploy (docker compose up + smoke test, or dry-run kubectl)
#
# Usage: ./scripts/local_ci.sh [--no-docker]
# =============================================================================
set -uo pipefail

cd "$(dirname "$0")/.."

NO_DOCKER=0
[ "${1:-}" = "--no-docker" ] && NO_DOCKER=1

PASS=0; FAIL=0
step()  { echo; echo "════════ $1 ════════"; }
ok()    { echo "✔ $1"; PASS=$((PASS+1)); }
bad()   { echo "✘ $1" >&2; FAIL=$((FAIL+1)); }

STAGE_TAG="$(date +%Y%m%d-%H%M%S)-local"

# ---- Stage 1: LINT ---------------------------------------------------------
step "STAGE 1/4 - LINT"
if ruff check . && ruff format --check .; then
  ok "ruff check + format"
else
  bad "lint failed"
  echo "Fix with: ruff check --fix . && ruff format ."
fi

# ---- Stage 2: TEST ---------------------------------------------------------
step "STAGE 2/4 - TEST"
if pytest --cov=app --cov-report=term-missing --cov-fail-under=80 -q; then
  ok "pytest (coverage >= 80%)"
else
  bad "tests failed"
fi

# ---- Stage 3: BUILD --------------------------------------------------------
step "STAGE 3/4 - BUILD"
IMAGE="cicd-demo:${STAGE_TAG}"
if [ "$NO_DOCKER" -eq 1 ]; then
  echo "docker disabled via --no-docker; skipping image build"
elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  # --network=host: needed in sandboxes where the build container has no DNS;
  # harmless elsewhere (GitHub Actions builds fine without it, but consistent)
  if docker build --network=host -t "$IMAGE" .; then
    ok "docker build -> $IMAGE"
  else
    bad "docker build failed"
  fi
else
  echo "docker not available/running; skipping image build"
fi

# ---- Stage 4: DEPLOY (local) ----------------------------------------------
step "STAGE 4/4 - DEPLOY (local smoke test)"
if [ "$NO_DOCKER" -eq 1 ]; then
  # Fall back to running the app directly with uvicorn
  uvicorn app.main:app --host 127.0.0.1 --port 8010 >/tmp/cicd-demo-uvicorn.log 2>&1 &
  PID=$!
  sleep 3
  if ./scripts/smoke_test.sh http://127.0.0.1:8010 20; then
    ok "uvicorn deploy + smoke test"
  else
    bad "smoke test failed"
    tail -30 /tmp/cicd-demo-uvicorn.log || true
  fi
  kill "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  export APP_PORT="${APP_PORT:-8010}"
  TAG="$STAGE_TAG" docker compose up -d --build
  if ./scripts/smoke_test.sh "http://127.0.0.1:${APP_PORT}" 60; then
    ok "docker compose deploy + smoke test"
  else
    bad "smoke test failed"
    docker compose logs --tail 40 || true
  fi
  docker compose down 2>/dev/null || true
else
  echo "docker unavailable; running uvicorn directly"
  uvicorn app.main:app --host 127.0.0.1 --port 8010 >/tmp/cicd-demo-uvicorn.log 2>&1 &
  PID=$!
  sleep 3
  if ./scripts/smoke_test.sh http://127.0.0.1:8010 20; then
    ok "uvicorn deploy + smoke test"
  else
    bad "smoke test failed"
  fi
  kill "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
fi

# ---- Summary ---------------------------------------------------------------
echo
echo "════════ PIPELINE SUMMARY ════════"
echo "  passed: $PASS   failed: $FAIL"
if [ "$FAIL" -eq 0 ]; then
  echo "  RESULT: SUCCESS - ready to push to GitHub"
  exit 0
else
  echo "  RESULT: FAILURE - fix the issues above" >&2
  exit 1
fi
