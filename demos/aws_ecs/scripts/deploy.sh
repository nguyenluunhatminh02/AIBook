#!/usr/bin/env bash
# Deploy the AWS ECS Fargate demo end-to-end:
#   1. Create ECR repo (if missing)
#   2. Build + push the app image (git SHA tag + latest)
#   3. Deploy/update the CloudFormation stack (VPC, ALB, cluster, task def, service)
#   4. Wait for the service to stabilize and print the demo URL
#
# Requirements: aws cli v2, docker, logged in to AWS (aws configure / SSO / env keys)
# Usage:
#   scripts/deploy.sh
#   AWS_REGION=us-west-2 DESIRED_COUNT=2 scripts/deploy.sh
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-aws-ecs-demo}"
AWS_REGION="${AWS_REGION:-us-east-1}"
STACK_NAME="${STACK_NAME:-${ENV_NAME}}"
DESIRED_COUNT="${DESIRED_COUNT:-1}"
REPO_NAME="${REPO_NAME:-${ENV_NAME}}"
IMAGE_TAG="${IMAGE_TAG:-$(git -C "${DEMO_DIR}" rev-parse --short HEAD 2>/dev/null || echo local)}"

command -v aws >/dev/null || { echo "ERROR: aws CLI not found. Install: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html" >&2; exit 1; }
command -v docker >/dev/null || { echo "ERROR: docker not found." >&2; exit 1; }

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
ECR_URI="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${REPO_NAME}"

echo "==> Account ${ACCOUNT_ID} | Region ${AWS_REGION} | Stack ${STACK_NAME} | Image ${ECR_URI}:${IMAGE_TAG}"

echo "==> [1/4] Ensuring ECR repository ${REPO_NAME}"
aws ecr describe-repositories --repository-names "${REPO_NAME}" --region "${AWS_REGION}" >/dev/null 2>&1 || \
  aws ecr create-repository --repository-name "${REPO_NAME}" --region "${AWS_REGION}" \
      --image-scanning-configuration scanOnPush=true \
      --tags key=Project,value="${ENV_NAME}" >/dev/null

echo "==> [2/4] Building and pushing image"
aws ecr get-login-password --region "${AWS_REGION}" | \
  docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com" >/dev/null
docker build -t "${ECR_URI}:${IMAGE_TAG}" -t "${ECR_URI}:latest" "${DEMO_DIR}/app"
docker push "${ECR_URI}:${IMAGE_TAG}"
docker push "${ECR_URI}:latest"

echo "==> [3/4] Deploying CloudFormation stack ${STACK_NAME}"
aws cloudformation deploy \
  --region "${AWS_REGION}" \
  --stack-name "${STACK_NAME}" \
  --template-file "${DEMO_DIR}/infra/ecs-fargate-alb.yaml" \
  --capabilities CAPABILITY_IAM \
  --no-fail-on-empty-changeset \
  --parameter-overrides \
      "EnvName=${ENV_NAME}" \
      "ImageUri=${ECR_URI}:${IMAGE_TAG}" \
      "DesiredCount=${DESIRED_COUNT}"

echo "==> [4/4] Waiting for service to stabilize"
CLUSTER_NAME="$(aws cloudformation describe-stacks --stack-name "${STACK_NAME}" --region "${AWS_REGION}" \
  --query "Stacks[0].Outputs[?OutputKey=='ClusterName'].OutputValue" --output text)"
SERVICE_NAME="$(aws cloudformation describe-stacks --stack-name "${STACK_NAME}" --region "${AWS_REGION}" \
  --query "Stacks[0].Outputs[?OutputKey=='ServiceName'].OutputValue" --output text)"
DEMO_URL="$(aws cloudformation describe-stacks --stack-name "${STACK_NAME}" --region "${AWS_REGION}" \
  --query "Stacks[0].Outputs[?OutputKey=='DemoUrl'].OutputValue" --output text)"

aws ecs wait services-stable --region "${AWS_REGION}" --cluster "${CLUSTER_NAME}" --services "${SERVICE_NAME}"

echo "==> Waiting for ALB health checks..."
for i in $(seq 1 30); do
  if curl -fsS --max-time 5 "${DEMO_URL}/health" >/dev/null 2>&1; then
    break
  fi
  [ "$i" -eq 30 ] && { echo "ERROR: ${DEMO_URL}/health not answering yet" >&2; exit 1; }
  sleep 10
done

echo
echo "DEPLOYED SUCCESSFULLY"
echo "  URL:     ${DEMO_URL}"
echo "  Cluster: ${CLUSTER_NAME}"
echo "  Service: ${SERVICE_NAME}"
echo
echo "Smoke test:"
echo "  ${DEMO_DIR}/scripts/smoke-test.sh ${DEMO_URL}"
echo "Cleanup:"
echo "  ${DEMO_DIR}/scripts/cleanup.sh"
