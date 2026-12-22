# Demo screenshots / video — placeholder

This directory is the placeholder for visual proof of the working deployment
(requirement: "Screenshot or demo video placeholder").

## What to capture after a real `terraform apply`

| File | Command / view | What it shows |
|---|---|---|
| `01-plan.png` | `terraform plan` | `Plan: 2 to add, 0 to change, 0 to destroy.` |
| `02-apply.png` | `terraform apply` | Resources being created + outputs |
| `03-bucket-console.png` | GCS console → Cloud Storage → Buckets | The `tf-hello-<project-id>` bucket in the list |
| `04-object-content.png` | `gcloud storage cat gs://<bucket>/hello.txt` | "Hello from Terraform!" object content |
| `05-destroy.png` | `terraform destroy` | Clean teardown confirmation |
| `demo.mp4` (optional) | screen recorder over the whole flow | 30–60 s end-to-end walkthrough |

Until the screenshots are captured on a machine with real GCP credentials, use
`placeholder.svg` as the stand-in image (referenced from `../README.md`).

## How to capture

```bash
# from demos/terraform/
PROJECT_ID=<your-project> ./scripts/deploy.sh apply
# then take the screenshots above, save them here with the names listed
PROJECT_ID=<your-project> ./scripts/deploy.sh destroy
```

Real terminal output from this environment (offline verification + full plan)
is already checked in:
- `../validation-output.txt` — `fmt` + `init` + `validate` run
- `../plan-output.txt` — full `terraform plan` (`Plan: 2 to add, 0 to change, 0 to destroy.`)
