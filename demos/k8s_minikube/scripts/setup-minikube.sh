#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# setup-minikube.sh — install kubectl + minikube (if missing) and start a
# local single-node Kubernetes cluster with the ingress addon enabled.
#
# Usage:
#   ./scripts/setup-minikube.sh            # idempotent, safe to re-run
#   CLUSTER_NAME=demo ./scripts/setup-minikube.sh
# ---------------------------------------------------------------------------
set -euo pipefail

CLUSTER_NAME="${CLUSTER_NAME:-k8s-minikube-demo}"
CPUS="${CPUS:-2}"
MEMORY_MB="${MEMORY_MB:-2048}"
PROFILE_EXISTS=0

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m OK\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m !\033[0m  %s\n' "$*"; }

# --- locate or install binaries -------------------------------------------
BIN_DIR="${BIN_DIR:-$HOME/.local/bin}"
mkdir -p "$BIN_DIR"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) export PATH="$BIN_DIR:$PATH" ;;
esac

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64)  GOARCH=amd64 ;;
  aarch64|arm64) GOARCH=arm64 ;;
  *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"

if ! command -v kubectl >/dev/null 2>&1; then
  log "Installing kubectl -> $BIN_DIR/kubectl"
  KVER="$(curl -fsSL https://dl.k8s.io/release/stable.txt)"
  curl -fsSL -o "$BIN_DIR/kubectl" "https://dl.k8s.io/release/${KVER}/bin/${OS}/${GOARCH}/kubectl"
  chmod +x "$BIN_DIR/kubectl"
  ok "kubectl $KVER installed"
else
  ok "kubectl already present: $(command -v kubectl)"
fi

if ! command -v minikube >/dev/null 2>&1; then
  log "Installing minikube -> $BIN_DIR/minikube"
  curl -fsSL -o "$BIN_DIR/minikube" \
    "https://storage.googleapis.com/minikube/releases/latest/minikube-${OS}-${GOARCH}"
  chmod +x "$BIN_DIR/minikube"
  ok "minikube installed: $(minikube version --short 2>/dev/null || true)"
else
  ok "minikube already present: $(command -v minikube)"
fi

# --- docker driver sanity check --------------------------------------------
if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker daemon is not running (or you lack permission)." >&2
  echo "Start Docker Desktop / the docker service, then re-run this script." >&2
  exit 1
fi
ok "Docker daemon reachable ($(docker version --format '{{.Server.Version}}' 2>/dev/null || echo '?'))"

# --- start the cluster ------------------------------------------------------
if minikube status -p "$CLUSTER_NAME" >/dev/null 2>&1 \
   && [ "$(minikube status -p "$CLUSTER_NAME" -f '{{.Host}}' 2>/dev/null)" = "Running" ]; then
  ok "minikube profile '$CLUSTER_NAME' already running"
else
  if minikube profile list 2>/dev/null | grep -q "$CLUSTER_NAME"; then
    log "Starting existing profile '$CLUSTER_NAME'"
    minikube start -p "$CLUSTER_NAME"
  else
    log "Creating cluster '$CLUSTER_NAME' (docker driver, ${CPUS} CPU / ${MEMORY_MB}MB)"
    minikube start -p "$CLUSTER_NAME" \
      --driver=docker \
      --cpus="$CPUS" \
      --memory="$MEMORY_MB" \
      --kubernetes-version=stable
  fi
fi
ok "cluster running"

# --- addons ------------------------------------------------------------------
log "Enabling addons: ingress, metrics-server"
minikube addons enable ingress -p "$CLUSTER_NAME" >/dev/null
minikube addons enable metrics-server -p "$CLUSTER_NAME" >/dev/null || warn "metrics-server addon failed (HPA will show <unknown> until it works)"
ok "ingress + metrics-server enabled"

kubectl config use-context "$CLUSTER_NAME" >/dev/null 2>&1 || true
log "Waiting for core components..."
kubectl -n ingress-nginx wait --for=condition=available pod \
  -l app.kubernetes.io/component=controller --timeout=180s >/dev/null 2>&1 \
  || warn "ingress-nginx controller not ready yet (it may still be pulling)"

echo
ok "Setup complete. Next: ./scripts/build-and-deploy.sh"