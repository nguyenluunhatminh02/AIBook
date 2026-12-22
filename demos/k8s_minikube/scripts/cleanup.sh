#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# cleanup.sh — tear the demo down (manifests first, optionally the cluster).
#
# Usage:
#   ./scripts/cleanup.sh               # delete demo resources, keep cluster
#   ./scripts/cleanup.sh --cluster     # also delete the minikube cluster
#   ./scripts/cleanup.sh --all         # cluster + locally built images
# ---------------------------------------------------------------------------
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLUSTER_NAME="${CLUSTER_NAME:-k8s-minikube-demo}"
NS="k8s-minikube-demo"
DELETE_CLUSTER=0
DELETE_IMAGES=0

for arg in "$@"; do
  case "$arg" in
    --cluster) DELETE_CLUSTER=1 ;;
    --all)     DELETE_CLUSTER=1; DELETE_IMAGES=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
ok()  { printf '\033[1;32m OK\033[0m %s\n' "$*"; }

if ! command -v kubectl >/dev/null 2>&1; then
  echo "kubectl not found — nothing to clean in-cluster."
else
  if kubectl get namespace "$NS" >/dev/null 2>&1; then
    log "Deleting namespace '$NS' (removes Deployment, Service, Ingress, HPA, PDB)"
    kubectl delete namespace "$NS" --timeout=120s
    ok "namespace '$NS' deleted"
  else
    ok "namespace '$NS' already gone"
  fi

  # Namespace deletion also removes the cluster-scoped objects we created;
  # these extra deletes are idempotent safety nets.
  kubectl delete -f "$DEMO_DIR/k8s/" --ignore-not-found --wait=false 2>/dev/null || true
fi

if [ "$DELETE_CLUSTER" -eq 1 ]; then
  if command -v minikube >/dev/null 2>&1; then
    log "Deleting minikube profile '$CLUSTER_NAME'"
    minikube delete -p "$CLUSTER_NAME" || true
    ok "cluster deleted"
  fi
fi

if [ "$DELETE_IMAGES" -eq 1 ] && command -v minikube >/dev/null 2>&1; then
  log "Removing built image k8s-minikube-demo from minikube (if it exists)"
  # Profile is already gone with --cluster; nothing else to do, but keep explicit
  # for the case images were loaded into the default profile.
  docker rmi k8s-minikube-demo:1.0.0 2>/dev/null || true
  ok "image cleanup attempted"
fi

echo
log "Cleanup finished. Remaining demo files on disk are untouched (this repo)."
