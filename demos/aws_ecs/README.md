# AWS ECS Fargate Deployment Demo

Complete, production-ready demo of deploying a containerized web application to AWS ECS Fargate with Application Load Balancer, automated CI/CD, and infrastructure-as-code.

## What You'll Build

- **Containerized Python web app** (standard library only, no dependencies)
- **AWS ECS Fargate cluster** (serverless containers, no EC2 instances to manage)
- **Application Load Balancer** (internet-facing, health checks, target groups)
- **VPC with 2 public subnets** (multi-AZ for high availability)
- **CloudFormation stack** (one-command infrastructure deployment)
- **GitHub Actions CI/CD** (automated build, test, deploy on push to main)
- **CloudWatch logging** (centralized container logs)

## Architecture

```
Internet
    |
    v
[Application Load Balancer] (port 80)
    |
    v
[Target Group] (health check: /health)
    |
    v
[ECS Fargate Service] (1-4 tasks)
    |
    v
[Task Definition] (256 CPU, 512 MB memory)
    |
    v
[Container] (Python app on port 8080)
    |
    v
[CloudWatch Logs] (/ecs/aws-ecs-demo)
```

## Prerequisites

### Local Development
- **Docker** (20.10+) - [Install](https://docs.docker.com/get-docker/)
- **AWS CLI v2** - [Install](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
- **Python 3.8+** (for local testing scripts)

### AWS Account
- AWS account with permissions to create:
  - ECS clusters, services, task definitions
  - ECR repositories
  - CloudFormation stacks
  - VPC, subnets, internet gateways, route tables
  - Application Load Balancers, target groups, listeners
  - IAM roles (ecsTaskExecutionRole, task role)
  - CloudWatch log groups
  - Security groups

### AWS Credentials
Configure AWS credentials using one of:
```bash
# Option 1: AWS CLI configure
aws configure

# Option 2: Environment variables
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_REGION=us-east-1

# Option 3: AWS SSO
aws sso login --profile my-profile
```

## Quick Start

### 1. Test Locally (Optional but Recommended)

Build and run the container locally to verify everything works before deploying to AWS:

```bash
cd demos/aws_ecs
chmod +x scripts/*.sh
./scripts/local-test.sh
```

This will:
- Build the Docker image
- Run the container on port 8080
- Wait for health checks to pass
- Run smoke tests against `http://localhost:8080`
- Stop the container when done

**Expected output:**
```
==> [1/3] Building image aws-ecs-demo:local
==> [2/3] Starting container on :8080
==> [3/3] Waiting for health check
    healthy after 3s
==> Smoke testing http://localhost:8080
  PASS  GET /health returns 200 (HTTP 200)
  PASS  /health body status=ok
  PASS  GET /api/info returns 200 (HTTP 200)
        app=aws-ecs-demo version=1.0.0 host=...
  PASS  GET / returns 200 (HTTP 200)
  PASS  index page renders demo banner
  PASS  GET /nope returns 404 (HTTP 404)
==> ALL SMOKE TESTS PASSED

LOCAL TEST PASSED
```

### 2. Deploy to AWS

One command deploys everything:

```bash
./scripts/deploy.sh
```

This will:
1. Create an ECR repository (if it doesn't exist)
2. Build the Docker image and push to ECR (tagged with git SHA + latest)
3. Deploy the CloudFormation stack (VPC, ALB, ECS cluster, service, IAM roles, logs)
4. Wait for the service to stabilize
5. Wait for ALB health checks to pass
6. Print the demo URL

**Expected output:**
```
==> Account 123456789012 | Region us-east-1 | Stack aws-ecs-demo | Image 123456789012.dkr.ecr.us-east-1.amazonaws.com/aws-ecs-demo:abc1234
==> [1/4] Ensuring ECR repository aws-ecs-demo
==> [2/4] Building and pushing image
==> [3/4] Deploying CloudFormation stack aws-ecs-demo
==> [4/4] Waiting for service to stabilize
==> Waiting for ALB health checks...

DEPLOYED SUCCESSFULLY
  URL:     http://aws-ecs-demo-alb-1234567890.us-east-1.elb.amazonaws.com
  Cluster: aws-ecs-demo-cluster
  Service: aws-ecs-demo-service

Smoke test:
  /path/to/demos/aws_ecs/scripts/smoke-test.sh http://aws-ecs-demo-alb-1234567890.us-east-1.elb.amazonaws.com
Cleanup:
  /path/to/demos/aws_ecs/scripts/cleanup.sh
```

### 3. Verify the Deployment

Open the demo URL in your browser or run the smoke test:

```bash
# Browser
open http://aws-ecs-demo-alb-1234567890.us-east-1.elb.amazonaws.com

# Or smoke test
./scripts/smoke-test.sh http://aws-ecs-demo-alb-1234567890.us-east-1.elb.amazonaws.com
```

You should see a status page showing:
- Hostname
- Uptime
- Container name
- Task ARN
- Cluster name

### 4. Clean Up

When you're done, tear down everything:

```bash
# Delete CloudFormation stack only (keeps ECR repo and task definitions)
./scripts/cleanup.sh

# Delete everything (stack + ECR repo + task definitions + local Docker image)
./scripts/cleanup.sh --all
```

**Expected output:**
```
==> [1/3] Deleting CloudFormation stack aws-ecs-demo (us-east-1)
    delete initiated; waiting for completion (usually 3-6 minutes)...
    stack deleted
==> [2/3] Skipping ECR/task-def/local-image cleanup (use --all to include)
==> [3/3] Done

CLEANUP COMPLETE
```

## Project Structure

```
demos/aws_ecs/
├── app/
│   ├── server.py              # Python web app (stdlib only)
│   └── Dockerfile             # Container image definition
├── infra/
│   ├── ecs-fargate-alb.yaml   # CloudFormation template (main stack)
│   ├── task-definition.json   # ECS task definition (reference)
│   ├── service-definition.json # ECS service definition (reference)
│   └── alb.json               # ALB configuration (reference)
├── scripts/
│   ├── deploy.sh              # One-command deployment
│   ├── cleanup.sh             # Tear down all resources
│   ├── local-test.sh          # Build and test locally
│   └── smoke-test.sh          # Verify endpoints work
└── README.md                  # This file
```

## Configuration

### Environment Variables

All scripts respect these environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `AWS_REGION` | `us-east-1` | AWS region for deployment |
| `ENV_NAME` | `aws-ecs-demo` | Name prefix for all resources |
| `STACK_NAME` | `$ENV_NAME` | CloudFormation stack name |
| `REPO_NAME` | `$ENV_NAME` | ECR repository name |
| `DESIRED_COUNT` | `1` | Number of Fargate tasks (0-4) |
| `IMAGE_TAG` | git SHA | Docker image tag |

### CloudFormation Parameters

The stack accepts these parameters (set in `deploy.sh` or CloudFormation console):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EnvName` | `aws-ecs-demo` | Name prefix for resources |
| `ImageUri` | public image | Container image URI (deploy.sh overrides) |
| `DesiredCount` | `1` | Number of tasks |
| `ContainerPort` | `8080` | Port the container listens on |
| `AppVersion` | `1.0.0` | App version (shown in UI) |
| `VpcCidr` | `10.0.0.0/16` | VPC CIDR block |

## CI/CD with GitHub Actions

The `.github/workflows/ecs-deploy.yml` workflow automates deployment:

### Setup

1. **Configure AWS OIDC** (recommended) or use AWS credentials:
   - Create an IAM OIDC identity provider for GitHub
   - Create an IAM role with ECS/ECR/CloudFormation permissions
   - Add the role ARN as a GitHub secret: `AWS_ROLE_ARN`

2. **Set GitHub repository variables** (optional):
   - `AWS_REGION`: AWS region (default: `us-east-1`)
   - `ENV_NAME`: Environment name (default: `aws-ecs-demo`)
   - `REPO_NAME`: ECR repo name (default: `aws-ecs-demo`)

### Workflow Triggers

- **Push to `main`**: Deploys automatically when files in `demos/aws_ecs/` change
- **Manual dispatch**: Trigger from GitHub Actions UI with custom parameters

### Workflow Steps

1. **Validate**: Lint CloudFormation template, validate JSON, run local tests
2. **Deploy**: Build image, push to ECR, deploy CloudFormation stack
3. **Wait**: Wait for service stability and ALB health checks
4. **Test**: Run smoke tests against the deployed URL
5. **Summary**: Post deployment summary to GitHub Actions

### Manual Deployment

```bash
# Trigger from GitHub CLI
gh workflow run ecs-deploy.yml \
  -f desired_count=2 \
  -f environment=production
```

## Cost Estimation

### Free Tier (First 12 Months)

If your AWS account is less than 12 months old:

| Resource | Free Tier Limit | Demo Usage | Cost |
|----------|----------------|------------|------|
| ECS Fargate | 1M vCPU-seconds, 90,000 GB-seconds | ~0.25 vCPU × 512 MB × 24h = 21,600 vCPU-sec, 43,200 GB-sec | **$0** |
| ALB | 750 hours | 730 hours/month | **$0** |
| CloudWatch Logs | 5 GB ingestion | ~10 MB/month | **$0** |
| ECR | 500 MB storage | ~50 MB | **$0** |

**Total (Free Tier): $0/month**

### After Free Tier (or Overages)

| Resource | Unit Price | Demo Usage | Monthly Cost |
|----------|-----------|------------|--------------|
| ECS Fargate (0.25 vCPU) | $0.04048/vCPU-hour | 0.25 × 730 = 182.5 vCPU-hours | $7.38 |
| ECS Fargate (0.5 GB) | $0.004445/GB-hour | 0.5 × 730 = 365 GB-hours | $1.62 |
| ALB | $0.0225/hour + $0.008/LCU-hour | 730 hours + minimal LCU | $16.43 + ~$0.50 |
| CloudWatch Logs | $0.50/GB ingestion | ~10 MB | $0.01 |
| ECR | $0.10/GB-month | ~50 MB | $0.01 |

**Total (After Free Tier): ~$25.95/month**

### Cost Optimization

- **Stop the service**: Set `DesiredCount=0` to stop tasks (keeps infrastructure, ~$17/month for ALB)
- **Delete the stack**: Run `./scripts/cleanup.sh` to stop all charges
- **Use smaller tasks**: Reduce CPU/memory in task definition (minimum: 0.25 vCPU, 0.5 GB)
- **Shorter log retention**: Already set to 7 days in the template

## Troubleshooting

### Local Testing Issues

**Problem**: `docker: command not found`
```bash
# Install Docker
# macOS: brew install --cask docker
# Linux: https://docs.docker.com/engine/install/
# Windows: https://docs.docker.com/docker-for-windows/install/
```

**Problem**: Container never becomes healthy
```bash
# Check container logs
docker logs aws-ecs-demo-local

# Run interactively
docker run -it --rm -p 8080:8080 aws-ecs-demo:local /bin/bash
python server.py
```

### AWS Deployment Issues

**Problem**: `aws: command not found`
```bash
# Install AWS CLI v2
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
sudo ./aws/install
```

**Problem**: `Unable to locate credentials`
```bash
# Configure credentials
aws configure
# Or set environment variables
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_REGION=us-east-1
```

**Problem**: CloudFormation stack creation fails
```bash
# Check stack events
aws cloudformation describe-stack-events \
  --stack-name aws-ecs-demo \
  --query "StackEvents[?ResourceStatus=='CREATE_FAILED']" \
  --output table

# Common issues:
# - Insufficient IAM permissions
# - VPC/subnet limits exceeded
# - ECR repository already exists with different settings
```

**Problem**: Service never stabilizes
```bash
# Check service events
aws ecs describe-services \
  --cluster aws-ecs-demo-cluster \
  --services aws-ecs-demo-service \
  --query "services[0].events" \
  --output table

# Check task logs
aws logs tail /ecs/aws-ecs-demo --follow

# Common issues:
# - Image pull failed (check ECR permissions)
# - Health checks failing (check app logs)
# - Security group blocking traffic
```

**Problem**: ALB returns 503 Service Unavailable
```bash
# Check target group health
aws elbv2 describe-target-health \
  --target-group-arn $(aws cloudformation describe-stacks \
    --stack-name aws-ecs-demo \
    --query "Stacks[0].Outputs[?OutputKey=='TargetGroupArn'].OutputValue" \
    --output text)

# Common issues:
# - No healthy targets (check task logs)
# - Security group blocking ALB -> task traffic
# - Health check path/port mismatch
```

### Cleanup Issues

**Problem**: Stack deletion fails
```bash
# Check stack events
aws cloudformation describe-stack-events \
  --stack-name aws-ecs-demo \
  --query "StackEvents[?ResourceStatus=='DELETE_FAILED']" \
  --output table

# Common issues:
# - S3 buckets with objects (not in this demo)
# - ENIs still attached (wait a few minutes, retry)
# - Retained log groups (delete manually if needed)
```

## Advanced Usage

### Multiple Environments

Deploy separate stacks for dev/staging/prod:

```bash
# Dev
ENV_NAME=aws-ecs-demo-dev DESIRED_COUNT=1 ./scripts/deploy.sh

# Staging
ENV_NAME=aws-ecs-demo-staging DESIRED_COUNT=2 ./scripts/deploy.sh

# Production
ENV_NAME=aws-ecs-demo-prod DESIRED_COUNT=3 ./scripts/deploy.sh
```

### Custom VPC

Use existing VPC instead of creating a new one:

1. Edit `infra/ecs-fargate-alb.yaml`
2. Remove the `Vpc`, `PublicSubnet1`, `PublicSubnet2` resources
3. Add parameters for existing subnet IDs
4. Update `ApplicationLoadBalancer` and `Service` to use those subnets

### HTTPS with ACM Certificate

Add HTTPS support:

1. Request a certificate in AWS Certificate Manager (ACM)
2. Add an HTTPS listener (port 443) to the ALB
3. Redirect HTTP to HTTPS
4. Update security groups to allow 443

### Auto Scaling

Add target tracking auto scaling:

```bash
aws application-autoscaling register-scalable-target \
  --service-namespace ecs \
  --scalable-dimension ecs:service:DesiredCount \
  --resource-id service/aws-ecs-demo-cluster/aws-ecs-demo-service \
  --min-capacity 1 \
  --max-capacity 10

aws application-autoscaling put-scaling-policy \
  --service-namespace ecs \
  --scalable-dimension ecs:service:DesiredCount \
  --resource-id service/aws-ecs-demo-cluster/aws-ecs-demo-service \
  --policy-name cpu-tracking \
  --policy-type TargetTrackingScaling \
  --target-tracking-scaling-policy-configuration \
      TargetValue=70.0,PredefinedMetricSpecification=PredefinedMetricType=ECSServiceAverageCPUUtilization
```

## Demo Video / Screenshots

### Expected Screenshots

1. **Local test passing**: Terminal output showing all smoke tests pass
2. **CloudFormation stack**: AWS Console showing stack resources (VPC, ALB, ECS, etc.)
3. **ECS service**: AWS Console showing running tasks and health status
4. **ALB target group**: AWS Console showing healthy targets
5. **Demo app**: Browser showing the status page with "DEPLOYED ON AWS ECS FARGATE" banner
6. **CloudWatch logs**: AWS Console showing container logs

### Recording a Demo Video

```bash
# Terminal 1: Deploy
./scripts/deploy.sh

# Terminal 2: Watch logs
aws logs tail /ecs/aws-ecs-demo --follow

# Browser: Open demo URL
open $(aws cloudformation describe-stacks \
  --stack-name aws-ecs-demo \
  --query "Stacks[0].Outputs[?OutputKey=='DemoUrl'].OutputValue" \
  --output text)

# Terminal 3: Scale up
aws ecs update-service \
  --cluster aws-ecs-demo-cluster \
  --service aws-ecs-demo-service \
  --desired-count 3

# Browser: Refresh to see different hostnames (load balancing)

# Cleanup
./scripts/cleanup.sh --all
```

## Learning Resources

- [AWS ECS Documentation](https://docs.aws.amazon.com/ecs/)
- [AWS Fargate Documentation](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/AWS_Fargate.html)
- [Application Load Balancers](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/introduction.html)
- [CloudFormation Template Reference](https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/template-reference.html)
- [AWS CLI Command Reference](https://docs.aws.amazon.com/cli/latest/reference/)

## License

This demo is provided as-is for educational purposes. Feel free to modify and use in your own projects.

## Support

For issues or questions:
1. Check the Troubleshooting section above
2. Review AWS service quotas and limits
3. Check CloudWatch logs for detailed error messages
4. Verify IAM permissions are sufficient
