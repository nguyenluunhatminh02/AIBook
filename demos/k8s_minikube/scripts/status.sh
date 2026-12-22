#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# status.sh — quick health/overview of the demo.
# ---------------------------------------------------------------------------
set -euo pipefail

NS="k8s-minikube-demo"

echo "=== Nodes ==="
kubectl get nodes -o wide 2>/dev/null || echo "(cluster not running)"
echo
echo "=== Workload ($NS) ==="
kubectl -n "$NS" get deploy,svc,ingress,hpa,pdb,pods -o wide 2>/dev/null || true
echo
echo "=== Recent events ==="
kubectl -n "$NS" get events --sort-by=.lastTimestamp 2>/dev/null | tail -n 15 || true
echo
echo "=== Pod logs (latest 5 lines per pod) ==="
kubectl -n "$NS" pods -l app=demo-app -o name 2>/dev/null | while read -r pod; do
  echo "--- $pod ---"
  kubectl -n "$NS" logs "$pod" --tail=5 2>/dev/null || true
done
