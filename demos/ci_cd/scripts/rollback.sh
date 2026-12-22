#!/usr/bin/env bash
# =============================================================================
# rollback.sh <environment> [target_image]
# Strategy (in order of preference):
#   1. If target_image given  -> roll the Deployment to that exact image tag.
#   2. Else if previous image recorded by deploy.sh -> roll to it.
#   3. Else -> kubectl rollout undo (uses K8s ReplicaSet history).
# Always verifies the rollout becomes ready afterwards.
# =============================================================================
set -euo pipefail

ENVIRONMENT="${1:?usage: rollback.sh <staging|production> [image]}"
TARGET_IMAGE="${2:-}"
NAMESPACE="cicd-demo"
DEPLOYMENT="cicd-demo"
TIMEOUT="120s"

case "$ENVIRONMENT" in
  staging|production) ;;
  *) echo "ERROR: unknown environment '$ENVIRONMENT'" >&2; exit 1 ;;
esac

echo "==> ROLLBACK initiated for [$ENVIRONMENT]"

if [ -n "$TARGET_IMAGE" ]; then
  echo "==> Rolling to requested image: $TARGET_IMAGE"
  kubectl -n "$NAMESPACE" set image deployment/$DEPLOYMENT api="$TARGET_IMAGE"
elif [ -f "/tmp/cicd-demo-${ENVIRONMENT}-previous-image" ]; then
  PREV="$(cat "/tmp/cicd-demo-${ENVIRONMENT}-previous-image")"
  if [ -n "$PREV" ] && [ "$PREV" != "<none>" ]; then
    echo "==> Rolling to previous image: $PREV"
    kubectl -n "$NAMESPACE" set image deployment/$DEPLOYMENT api="$PREV"
  else
    echo "==> No previous image recorded; using rollout history"
    kubectl -n "$NAMESPACE" rollout undo deployment/$DEPLOYMENT
  fi
else
  echo "==> No previous image recorded; using rollout history"
  kubectl -n "$NAMESPACE" rollout undo deployment/$DEPLOYMENT
fi

kubectl -n "$NAMESPACE" annotate deployment "$DEPLOYMENT" \
  "kubernetes.io/change-cause=rollback at $(date -u +%FT%TZ)" --overwrite

echo "==> Waiting for rollback rollout (timeout=$TIMEOUT)..."
kubectl -n "$NAMESPACE" rollout status deployment "$DEPLOYMENT" --timeout="$TIMEOUT"
echo "==> ROLLBACK COMPLETE for [$ENVIRONMENT]"
kubectl -n "$NAMESPACE" get deployment "$DEPLOYMENT" -o wide
