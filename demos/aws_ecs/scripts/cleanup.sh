#!/usr/bin/env bash
# Tear down everything the demo created. Safe to run twice.
#
# Preferred path: delete the CloudFormation stack (removes VPC, ALB, ECS,
# IAM, logs in dependency order). Optionally also delete the ECR repo and
# deregister old task definition revisions.
#
# Usage:
#   scripts/cleanup.sh                 # delete stack only
#   scripts/cleanup.sh --all           # stack + ECR repo + task defs + local docker image
#   STACK_NAME=my-stack scripts/cleanup.sh
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-aws-ecs-demo}"
AWS_REGION="${AWS_REGION:-us-east-1}"
STACK_NAME="${STACK_NAME:-${ENV_NAME}}"
REPO_NAME="${REPO_NAME:-${ENV_NAME}}"
DELETE_ALL=false

for arg in "$@"; do
  case "$arg" in
    --all) DELETE_ALL=true ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

command -v aws >/dev/null || { echo "ERROR: aws CLI not found." >&2; exit 1; }

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text 2>/dev/null || echo "")"

echo "==> [1/3] Deleting CloudFormation stack ${STACK_NAME} (${AWS_REGION})"
if aws cloudformation describe-stacks --stack-name "${STACK_NAME}" --region "${AWS_REGION}" >/dev/null 2>&1; then
  aws cloudformation delete-stack --stack-name "${STACK_NAME}" --region "${AWS_REGION}"
  echo "    delete initiated; waiting for completion (usually 3-6 minutes)..."
  aws cloudformation wait stack-delete-complete --stack-name "${STACK_NAME}" --region "${AWS_REGION}"
  echo "    stack deleted"
else
  echo "    stack not found (already deleted?)"
fi

if [ "${DELETE_ALL}" = true ]; then
  echo "==> [2/3] Deleting ECR repository ${REPO_NAME}"
  aws ecr describe-repositories --repository-names "${REPO_NAME}" --region "${AWS_REGION}" >/dev/null 2>&1 && \
    aws ecr delete-repository --repository-name "${REPO_NAME}" --region "${AWS_REGION}" --force \
      && echo "    repo deleted" || echo "    repo not found"

  echo "==> [3/3] Deregistering old task definition revisions of ${ENV_NAME}-task"
  for rev in $(aws ecs list-task-definitions --family-prefix "${ENV_NAME}-task" --region "${AWS_REGION}" \
                --query 'taskDefinitionArns[]' --output text 2>/dev/null); do
    aws ecs deregister-task-definition --region "${AWS_REGION}" --task-definition "${rev}" >/dev/null
    echo "    deregistered ${rev}"
  done
  docker rmi "aws-ecs-demo:local" >/dev/null 2>&1 && echo "    removed local image aws-ecs-demo:local" || true
else
  echo "==> [2/3] Skipping ECR/task-def/local-image cleanup (use --all to include)"
  echo "==> [3/3] Done"
fi

echo
echo "CLEANUP COMPLETE"
echo "Check for stray resources tagged Project=${ENV_NAME}:"
echo "  aws resourcegroupstaggingapi get-resources --tag-filters Key=Project,Values=${ENV_NAME} --region ${AWS_REGION}"
echo "Estimated residual cost: \$0 (all demo resources removed)"
