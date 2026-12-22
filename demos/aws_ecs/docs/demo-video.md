# Demo Video Placeholder

A screen recording of the end-to-end demo. Record ~2-5 minutes covering the flow below and save as `demo-video.mp4` in this directory.

## Recording plan

1. **Intro (0:00-0:20)** — Show the architecture diagram from `README.md` and state the goal: deploy a container to AWS ECS Fargate behind an ALB with one command.
2. **Local test (0:20-0:50)** — Run `./scripts/local-test.sh`, show all smoke tests passing, open `http://localhost:8080`.
3. **Deploy (0:50-2:00)** — Run `./scripts/deploy.sh`, show ECR push, CloudFormation creating resources (VPC → ALB → ECS), service stabilizing, final URL printed.
4. **Verify (2:00-2:40)** — Open the ALB URL in the browser, show the status page with task/cluster ARN; hit `/api/info` and `/health`.
5. **Scale & load balance (2:40-3:10)** — `aws ecs update-service --desired-count 3`, refresh browser a few times to show different hostnames (tasks behind the ALB).
6. **CI/CD (optional, 3:10-4:00)** — Push a commit, show the GitHub Actions workflow building, pushing to ECR, deploying, smoke testing.
7. **Cleanup (4:00-4:40)** — Run `./scripts/cleanup.sh --all`, show stack deleting, confirm zero residual cost.

## Capture checklist

- [ ] Terminal font large enough to read
- [ ] AWS Console in dark mode, no account ID/credentials visible (blur `aws sts get-caller-identity` output if shown)
- [ ] Show costs: AWS Billing console "Free Tier" usage or the cost table from README
- [ ] End frame: `CLEANUP COMPLETE` + "estimated residual cost: $0"

## Status

- [ ] `demo-video.mp4` recorded and saved here

> Note: recording requires a real AWS account deployment. This demo repo ships with a placeholder only.
