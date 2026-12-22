#!/usr/bin/env bash
# =============================================================================
# deploy.sh <environment> <image>
# Applies the K8s manifests with the given image and waits for a healthy
# rollout. Exits non-zero if the rollout does not become ready (the caller
# - CI or a human - is then expected to run rollback.sh).
#
# Usage: ./scripts/deploy.sh staging ghcr.io/owner/repo:abc123
# =============================================================================
set -euo pipefail

ENVIRONMENT="${1:?usage: deploy.sh <staging|production> <image>}"
IMAGE="${2:?usage: deploy.sh <staging|production> <image>}"
NAMESPACE="cicd-demo"
DEPLOYMENT="cicd-demo"
TIMEOUT="120s"

case "$ENVIRONMENT" in
  staging|production) ;;
  *) echo "ERROR: unknown environment '$ENVIRONMENT'" >&2; exit 1 ;;
esac

echo "==> Deploying $IMAGE to [$ENVIRONMENT]"

# Remember what we are replacing (used by rollback.sh)
PREVIOUS_IMAGE="$(kubectl -n "$NAMESPACE" get deployment "$DEPLOYMENT" \
  -o jsonpath='{.spec.template.spec.containers[0].image}' 2>/dev/null || echo "")"
echo "==> Previous image: ${PREVIOUS_IMAGE:-<none>}"

kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/service.yaml

# Substitute the image into the manifest and apply it
kubectl -n "$NAMESPACE" create deployment "$DEPLOYMENT" \
  --image="$IMAGE" --replicas=2 --dry-run=client -o yaml \
  > /tmp/cicd-demo-deploy.yaml 2>/dev/null || true

sed "s|ghcr.io/OWNER/REPO:latest|${IMAGE}|" k8s/deployment.yaml \
  | kubectl apply -f -

kubectl -n "$NAMESPACE" annotate deployment "$DEPLOYMENT" \
  "kubernetes.io/change-cause=deploy $IMAGE at $(date -u +%FT%TZ)" --overwrite

echo "==> Waiting for rollout (timeout=$TIMEOUT)..."
if kubectl -n "$NAMESPACE" rollout status deployment "$DEPLOYMENT" --timeout="$TIMEOUT"; then
  echo "==> Rollout OK: $IMAGE is live in [$ENVIRONMENT]"
  # Persist for the rollback script
  echo "$PREVIOUS_IMAGE" > "/tmp/cicd-demo-${ENVIRONMENT}-previous-image"
  exit 0
else
  echo "==> Rollout FAILED for $IMAGE in [$ENVIRONMENT]" >&2
  exit 1
fi
