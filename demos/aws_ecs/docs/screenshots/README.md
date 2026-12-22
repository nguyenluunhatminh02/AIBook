# Screenshots

Screenshot placeholders for the AWS ECS Fargate deployment demo. Capture these during/after a real deployment and save them here with the exact filenames below.

## Expected screenshots

| File | What to capture | How |
|------|-----------------|-----|
| `01-local-test.png` | Terminal showing `LOCAL TEST PASSED` with all smoke tests green | Run `./scripts/local-test.sh`, screenshot the terminal |
| `02-cloudformation-stack.png` | AWS Console > CloudFormation > stack `aws-ecs-demo` with status `CREATE_COMPLETE` | Console screenshot after `./scripts/deploy.sh` |
| `03-ecs-service.png` | AWS Console > ECS > cluster `aws-ecs-demo-cluster` > service > running tasks, all `RUNNING`/healthy | Console screenshot |
| `04-alb-targets-healthy.png` | AWS Console > EC2 > Target Groups > `aws-ecs-demo-tg` > Target health = `healthy` | Console screenshot |
| `05-demo-app-in-browser.png` | Browser at the ALB URL showing the "DEPLOYED ON AWS ECS FARGATE" status page | Open the `DemoUrl` stack output |
| `06-cloudwatch-logs.png` | CloudWatch Logs > `/ecs/aws-ecs-demo` showing request log lines | Console screenshot |
| `07-cicd-run.png` | GitHub Actions run of `Deploy to AWS ECS Fargate` with all jobs green | Actions tab screenshot |

## Status

- [ ] 01-local-test.png
- [ ] 02-cloudformation-stack.png
- [ ] 03-ecs-service.png
- [ ] 04-alb-targets-healthy.png
- [ ] 05-demo-app-in-browser.png
- [ ] 06-cloudwatch-logs.png
- [ ] 07-cicd-run.png

> Note: screenshots require a real AWS account deployment. This demo repo ships with placeholders only.
