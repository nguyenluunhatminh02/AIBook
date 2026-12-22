#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# build-and-deploy.sh — build the demo image inside minikube's docker daemon,
# apply all k8s/ manifests, and wait until the rollout is healthy.
#
# Usage:
#   ./scripts/build-and-deploy.sh
# ---------------------------------------------------------------------------
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLUSTER_NAME="${CLUSTER_NAME:-k8s-minikube-demo}"
IMAGE_TAG="${IMAGE_TAG:-k8s-minikube-demo:1.0.0}"
NS="k8s-minikube-demo"

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m OK\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31mERR\033[0m %s\n' "$*" >&2; exit 1; }

command -v minikube >/dev/null 2>&1 || fail "minikube not found — run ./scripts/setup-minikube.sh first"
command -v kubectl   >/dev/null 2>&1 || fail "kubectl not found — run ./scripts/setup-minikube.sh first"
minikube status -p "$CLUSTER_NAME" >/dev/null 2>&1 \
  || fail "minikube profile '$CLUSTER_NAME' is not running — run ./scripts/setup-minikube.sh first"

cd "$DEMO_DIR"

log "Building image $IMAGE_TAG inside minikube (no local docker daemon needed)"
# `minikube image build` builds directly into the cluster's docker daemon,
# so the node never has to pull from a registry.
minikube image build -p "$CLUSTER_NAME" -t "$IMAGE_TAG" . >/dev/null \
  || fail "image build failed"
ok "image built: $IMAGE_TAG"

log "Applying manifests from k8s/"
kubectl apply -f k8s/00-namespace.yaml
kubectl apply -f k8s/10-deployment.yaml
kubectl apply -f k8s/20-service.yaml
kubectl apply -f k8s/30-ingress.yaml
kubectl apply -f k8s/40-hpa.yaml
kubectl apply -f k8s/50-pdb.yaml
ok "all resources applied"

log "Waiting for rollout (deployment/demo-app)..."
kubectl -n "$NS" rollout status deployment/demo-app --timeout=180s
ok "rollout complete"

echo
log "Current state:"
kubectl -n "$NS" get deploy,svc,ingress,hpa,pdb,pods -o wide

echo
cat <<EOF
Next steps:
  ./scripts/status.sh                 # cluster + app overview
  ./scripts/load-test.sh              # exercise the Service with concurrent load
  curl \$(minikube service demo-app -n $NS --url)   # hit the app via Service
EOF
