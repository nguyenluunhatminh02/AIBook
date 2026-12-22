#!/usr/bin/env bash
# Smoke test any base URL (local container or deployed ALB).
# Usage: scripts/smoke-test.sh [BASE_URL]     default: http://localhost:8080
set -euo pipefail

BASE_URL="${1:-http://localhost:8080}"
BASE_URL="${BASE_URL%/}"
FAIL=0

check() {
  local name="$1" expected="$2" actual="$3"
  if [ "${expected}" = "${actual}" ]; then
    echo "  PASS  ${name} (HTTP ${actual})"
  else
    echo "  FAIL  ${name} (expected HTTP ${expected}, got ${actual:-none})"
    FAIL=1
  fi
}

echo "==> Smoke testing ${BASE_URL}"

code=$(curl -s -o /tmp/ecs-health.json -w "%{http_code}" --max-time 10 "${BASE_URL}/health" || echo "000")
check "GET /health returns 200" 200 "${code}"
if [ "${code}" = "200" ]; then
  if grep -q '"status": *"ok"\|"status":"ok"' /tmp/ecs-health.json 2>/dev/null || python3 -c "import json,sys; sys.exit(0 if json.load(open('/tmp/ecs-health.json')).get('status')=='ok' else 1)" 2>/dev/null; then
    echo "  PASS  /health body status=ok"
  else
    echo "  FAIL  /health body status!=ok: $(cat /tmp/ecs-health.json)"
    FAIL=1
  fi
fi

code=$(curl -s -o /tmp/ecs-api.json -w "%{http_code}" --max-time 10 "${BASE_URL}/api/info" || echo "000")
check "GET /api/info returns 200" 200 "${code}"
if [ "${code}" = "200" ]; then
  echo "        $(python3 -c "import json;d=json.load(open('/tmp/ecs-api.json'));print('app=%s version=%s host=%s' % (d.get('app'), d.get('version'), d.get('host')))" 2>/dev/null || echo "(body not parseable)")"
fi

code=$(curl -s -o /tmp/ecs-index.html -w "%{http_code}" --max-time 10 "${BASE_URL}/" || echo "000")
check "GET / returns 200" 200 "${code}"
if [ "${code}" = "200" ] && grep -qi "ecs fargate" /tmp/ecs-index.html 2>/dev/null; then
  echo "  PASS  index page renders demo banner"
else
  echo "  FAIL  index page missing demo banner"
  FAIL=1
fi

code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 10 "${BASE_URL}/nope" || echo "000")
check "GET /nope returns 404" 404 "${code}"

if [ "${FAIL}" -eq 0 ]; then
  echo "==> ALL SMOKE TESTS PASSED"
else
  echo "==> SMOKE TESTS FAILED" >&2
  exit 1
fi
