#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# load-test.sh — fire concurrent HTTP load at the demo Service and report
# throughput + latency stats. Also shows which pods answered (load balancing).
#
# Usage:
#   ./scripts/load-test.sh                          # defaults: 500 req, 20 conc.
#   ./scripts/load-test.sh 2000 50                  # 2000 requests, 50 concurrent
#   ./scripts/load-test.sh --via ingress            # go through demo.local Ingress
#   ./scripts/load-test.sh --url http://127.0.0.1/  # explicit target
#
# Prefers `hey` or `ab` if installed; otherwise uses a built-in pure-bash
# concurrent curl driver (no extra dependencies).
# ---------------------------------------------------------------------------
set -euo pipefail

NS="k8s-minikube-demo"
CLUSTER_NAME="${CLUSTER_NAME:-k8s-minikube-demo}"
VIA="service"
URL=""
TOTAL=500
CONCURRENCY=20

while [ $# -gt 0 ]; do
  case "$1" in
    --via) VIA="$2"; shift 2 ;;
    --url) URL="$2"; shift 2 ;;
    --help|-h) sed -n '2,15p' "$0"; exit 0 ;;
    *)
      if [[ "$1" =~ ^[0-9]+$ ]]; then
        if [ "$TOTAL" = "500" ]; then TOTAL="$1"; else CONCURRENCY="$1"; fi
        shift
      else
        echo "Unknown arg: $1" >&2; exit 1
      fi ;;
  esac
done

command -v kubectl >/dev/null 2>&1 || { echo "kubectl not found" >&2; exit 1; }

# --- resolve target URL ------------------------------------------------------
if [ -z "$URL" ]; then
  case "$VIA" in
    ingress)
      # ingress-nginx with docker driver publishes on the minikube IP;
      # fall back to `minikube tunnel` style localhost if reachable.
      MINIKUBE_IP="$(minikube ip -p "$CLUSTER_NAME" 2>/dev/null || echo 127.0.0.1)"
      URL="http://${MINIKUBE_IP}/"
      HOST_HEADER="demo.local"
      ;;
    service|*)
      # `minikube service --url` prints a tunnel URL (blocking until Ctrl-C
      # in some versions) — use port-forward instead for non-interactive use.
      URL=""
      HOST_HEADER=""
      ;;
  esac
fi

start_port_forward() {
  # Port-forward the ClusterIP Service to a local ephemeral port.
  PF_PORT="${PF_PORT:-18080}"
  kubectl -n "$NS" port-forward svc/demo-app "${PF_PORT}:80" >/dev/null 2>&1 &
  PF_PID=$!
  trap 'kill "$PF_PID" 2>/dev/null || true' EXIT
  for _ in $(seq 1 30); do
    curl -sf "http://127.0.0.1:${PF_PORT}/healthz" >/dev/null 2>&1 && break
    sleep 0.3
  done
  URL="http://127.0.0.1:${PF_PORT}/api/info"
  HOST_HEADER=""
}

if [ -z "$URL" ]; then
  start_port_forward
fi

if [ -n "${HOST_HEADER:-}" ]; then
  CURL_EXTRA=(-H "Host: ${HOST_HEADER}")
else
  CURL_EXTRA=()
fi

echo "Target : $URL ${HOST_HEADER:+(Host: $HOST_HEADER)}"
echo "Load   : $TOTAL requests, $CONCURRENCY concurrent"
echo

# --- pick driver -------------------------------------------------------------
if command -v hey >/dev/null 2>&1; then
  echo "Driver : hey"
  hey -n "$TOTAL" -c "$CONCURRENCY" "${CURL_EXTRA[@]}" "$URL"
  exit 0
fi

if command -v ab >/dev/null 2>&1; then
  echo "Driver : ab"
  ab -n "$TOTAL" -c "$CONCURRENCY" "${CURL_EXTRA[@]+"${CURL_EXTRA[@]}"}" "$URL"
  exit 0
fi

# --- fallback: pure bash + curl ----------------------------------------------
echo "Driver : built-in bash/curl (install 'hey' for nicer stats)"
TMPDIR_L="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_L"; kill "${PF_PID:-}" 2>/dev/null || true' EXIT

START_TS=$(date +%s.%N)

# Track load-job PIDs explicitly: a plain `wait` would also block on the
# port-forward process and hang the script after the test finishes.
load_pids=()
for i in $(seq 1 "$TOTAL"); do
  (
    T0=$(date +%s.%N)
    CODE=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 ${CURL_EXTRA[@]+"${CURL_EXTRA[@]}"} "$URL" || echo 000)
    T1=$(date +%s.%N)
    echo "$CODE $(awk -v a="$T0" -v b="$T1" 'BEGIN{printf "%.3f", (b-a)*1000}')" >> "$TMPDIR_L/results"
  ) &
  load_pids+=($!)
  # throttle to CONCURRENCY in flight
  if [ $(( i % CONCURRENCY )) -eq 0 ]; then
    wait "${load_pids[@]}" 2>/dev/null || true
    load_pids=()
  fi
done
wait "${load_pids[@]}" 2>/dev/null || true
END_TS=$(date +%s.%N)

TOTAL_MS=$(awk -v a="$START_TS" -v b="$END_TS" 'BEGIN{printf "%.3f", (b-a)*1000}')
N=$(wc -l < "$TMPDIR_L/results" | tr -d ' ')

awk -v n="$N" -v wall="$TOTAL_MS" '
  { code[$1]++; lat[nr++]=$2; sum+=$2; if($2>max)max=$2; if(min==""||$2<min)min=$2 }
  END {
    # sort latencies (insertion sort, n is small enough)
    for(i=0;i<nr;i++) for(j=i+1;j<nr;j++) if(lat[j]<lat[i]){t=lat[i];lat[i]=lat[j];lat[j]=t}
    p50=int(nr*0.50); p95=int(nr*0.95); p99=int(nr*0.99)
    if(p50>=nr)p50=nr-1; if(p95>=nr)p95=nr-1; if(p99>=nr)p99=nr-1
    printf "Requests : %d\n", n
    printf "Wall time: %.0f ms\n", wall
    printf "Throughput: %.1f req/s\n", n/(wall/1000)
    printf "Latency  : min %.1f ms | avg %.1f ms | p50 %.1f ms | p95 %.1f ms | p99 %.1f ms | max %.1f ms\n", min, sum/nr, lat[p50], lat[p95], lat[p99], max
    for (c in code) printf "HTTP %s  : %d\n", c, code[c]
  }
' "$TMPDIR_L/results"

echo
echo "=== Pod distribution (10 requests to Service ClusterIP from inside the cluster) ==="
# NOTE: kubectl port-forward sticks to ONE endpoint, so it cannot show
# load balancing. Exec into a demo pod and wget the Service name instead —
# that goes through kube-proxy and spreads across all 3 replicas.
for _ in $(seq 1 10); do
  kubectl -n "$NS" exec deploy/demo-app -- \
    wget -qO- "http://demo-app/api/info" 2>/dev/null \
    | grep -o '"pod": *"[^"]*"' || true
done | sort | uniq -c | sort -rn
