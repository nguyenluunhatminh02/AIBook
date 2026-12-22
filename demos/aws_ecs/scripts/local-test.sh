#!/usr/bin/env bash
# Build the demo image and run it locally with Docker, then smoke test it.
# Usage: scripts/local-test.sh
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-aws-ecs-demo:local}"
CONTAINER="${CONTAINER:-aws-ecs-demo-local}"
PORT="${PORT:-8080}"

echo "==> [1/3] Building image ${IMAGE}"
docker build -t "${IMAGE}" "${DEMO_DIR}/app"

echo "==> [2/3] Starting container on :${PORT}"
docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true
docker run -d --name "${CONTAINER}" -p "${PORT}:8080" -e APP_VERSION=1.0.0-local "${IMAGE}" >/dev/null

cleanup() {
  echo "==> Stopping container ${CONTAINER}"
  docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "==> [3/3] Waiting for health check"
for i in $(seq 1 30); do
  if curl -fsS "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    echo "    healthy after ${i}s"
    break
  fi
  if [ "$i" -eq 30 ]; then
    echo "ERROR: container never became healthy" >&2
    docker logs "${CONTAINER}" >&2 || true
    exit 1
  fi
  sleep 1
done

"${DEMO_DIR}/scripts/smoke-test.sh" "http://localhost:${PORT}"

echo
echo "LOCAL TEST PASSED"
echo "App is running at http://localhost:${PORT} (container stops when this script exits)"
echo "To keep it running: docker run -d --name ${CONTAINER} -p ${PORT}:8080 ${IMAGE}"
