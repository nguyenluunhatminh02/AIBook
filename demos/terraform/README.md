# terraform_hello — Hello World with Terraform on GCP Cloud Storage

A minimal, working Terraform project that provisions **one private Google Cloud
Storage bucket** plus a `hello.txt` object inside it. It is the smallest useful
"hello world" for infrastructure-as-code: one provider, two resources, everything
configurable through `variables.tf`.

![Screenshot placeholder](docs/screenshots/placeholder.svg)

> The image above is a **placeholder** — replace it with real captures after you
> apply on your own GCP project. See [`docs/screenshots/README.md`](docs/screenshots/README.md).

---

## What gets created

```
Terraform state
└── google_storage_bucket.hello          # private, uniform bucket-level access
    └── google_storage_bucket_object.hello  # hello.txt
```

| Resource | Purpose |
|---|---|
| `google_storage_bucket.hello` | A bucket named `tf-hello-<project_id>` (or your custom name), `STANDARD` class, location `US`, uniform bucket-level access enforced, public access prevented |
| `google_storage_bucket_object.hello` | A small text object `hello.txt` proving end-to-end apply worked |

State stays **local** (no remote backend) on purpose — this is a demo.

---

## Prerequisites

1. **Terraform >= 1.5** — <https://developer.hashicorp.com/terraform/install>
   ```bash
   terraform version
   ```
2. **A GCP project** with the Cloud Storage API enabled (enabled by default on new projects):
   ```bash
   gcloud services enable storage.googleapis.com --project <YOUR_PROJECT_ID>
   ```
3. **GCP credentials** — Application Default Credentials, either:
   ```bash
   # Option A: gcloud CLI (easiest)
   gcloud auth application-default login

   # Option B: service-account key
   export GOOGLE_CREDENTIALS=/path/to/service-account.json
   ```
4. (Optional) `gcloud` CLI for the post-apply verification command.

> **Note:** An empty demo bucket is covered by the GCP free tier (see
> [Cost estimation](#cost-estimation)); billing must still be *enabled* on the
> project for the API to accept creates, even for $0 usage.

---

## Step-by-step: apply

```bash
cd demos/terraform

# 1. (optional) give your inputs a permanent home
cp terraform.tfvars.example terraform.tfvars
$EDITOR terraform.tfvars        # set project_id = "your-gcp-project-id"

# 2. download the Google provider (~1 min first time)
terraform init

# 3. preview exactly what will be created — nothing is touched yet
terraform plan -var project_id="your-gcp-project-id"
#   ... Plan: 2 to add, 0 to change, 0 to destroy.

# 4. create the infrastructure (type `yes` when prompted)
terraform apply -var project_id="your-gcp-project-id"
#   Apply complete! Resources: 2 added, 0 changed, 0 destroyed.

# 5. read the outputs
terraform output
#   bucket_name        = "tf-hello-your-gcp-project-id"
#   bucket_url         = "https://storage.googleapis.com/tf-hello-your-gcp-project-id"
#   read_hello_command = "gcloud storage cat gs://tf-hello-your-gcp-project-id/hello.txt"

# 6. verify the object really exists
gcloud storage cat gs://$(terraform output -raw bucket_name)/hello.txt
#   Hello from Terraform!
#   ...
```

Or use the bundled helper (does init + plan + apply + verify in one go):

```bash
PROJECT_ID=your-gcp-project-id ./scripts/deploy.sh apply
```

### Expected apply output

See [`docs/plan-output.txt`](docs/plan-output.txt) for a full, real
`terraform plan` transcript captured in this repo
(`Plan: 2 to add, 0 to change, 0 to destroy.`).

---

## Step-by-step: destroy (cleanup)

```bash
cd demos/terraform

# tear everything down — bucket + object are deleted
terraform destroy -var project_id="your-gcp-project-id"
#   Destroy complete! Resources: 2 destroyed.

# or, equivalently:
PROJECT_ID=your-gcp-project-id ./scripts/deploy.sh destroy
```

Because `force_destroy = true` (default in `variables.tf`), the bucket is
deleted **even if objects remain** — convenient for demos, dangerous for real
data. Set it to `false` for production.

### Full cleanup checklist

- [ ] `terraform destroy` succeeded (`Resources: 2 destroyed`)
- [ ] (optional) local artifacts: `rm -rf .terraform/ *.tfstate terraform.tfvars tfplan`
      — `.terraform.lock.hcl` is safe and recommended to keep
- [ ] (optional) delete the service-account key / revoke `gcloud` ADC if you no longer need them:
      `gcloud auth application-default logout`
- [ ] (optional) delete the whole GCP project if this was a throwaway sandbox

Verify nothing is left in the cloud:

```bash
gcloud storage ls --project your-gcp-project-id | grep tf-hello || echo "clean"
```

---

## Variables

Defined in [`variables.tf`](variables.tf); override via `terraform.tfvars`,
`-var name=value`, or `TF_VAR_name` environment variables.

| Name | Type | Default | Description |
|---|---|---|---|
| `project_id` | `string` | *(required)* | GCP project that owns the bucket |
| `bucket_name` | `string` | `null` → `tf-hello-<project_id>` | Globally unique bucket name (validated) |
| `region` | `string` | `us-central1` | Provider default region |
| `location` | `string` | `US` | Bucket region or multi-region (`US`, `EU`, `ASIA`, …) |
| `storage_class` | `string` | `STANDARD` | `STANDARD` \| `NEARLINE` \| `COLDLINE` \| `ARCHIVE` |
| `versioning_enabled` | `bool` | `false` | Object versioning |
| `force_destroy` | `bool` | `true` | Allow `destroy` while objects exist |
| `labels` | `map(string)` | `{environment="demo", managed-by="terraform", project="terraform-hello"}` | Cost-attribution labels |

## Outputs

Defined in [`outputs.tf`](outputs.tf).

| Output | Example | Description |
|---|---|---|
| `bucket_name` | `tf-hello-my-project` | Bucket name |
| `bucket_url` | `https://storage.googleapis.com/tf-hello-my-project` | HTTPS URL (auth required — bucket is private) |
| `bucket_self_link` | `https://www.googleapis.com/storage/v1/b/...` | API self-link |
| `bucket_location` | `US` | Region/multi-region |
| `hello_object_path` | `tf-hello-my-project/hello.txt` | Object path |
| `read_hello_command` | `gcloud storage cat gs://...` | Copy-paste verification command |

---

## Cost estimation

**This demo costs ≈ $0.00 / month** when kept within free-tier limits: an empty
bucket holding one ~200-byte object generates no measurable storage or
operation charges.

### GCP Cloud Storage — always-free tier (no expiry)

| Free allowance (per month) | Covered by this demo? |
|---|---|
| 5 GB-months **US multi-region Standard storage** | ✅ bucket is `location = "US"`, object is bytes |
| 5,000 Class A operations (writes) | ✅ ~4 ops per apply/destroy |
| 50,000 Class B operations (reads) | ✅ reads are manual/occasional |

New GCP accounts also receive a **$300 credit for 90 days**, which covers any
usage beyond the free tier while you experiment.

### If you exceed the free tier (approximate list prices)

| Item | Price | This demo |
|---|---|---|
| Standard storage, US multi-region | ~$0.026 / GB-month | 5 GB × $0.026 ≈ **$0.13/mo** at the free-tier ceiling |
| Standard storage, US region (e.g. `us-central1`) | ~$0.020 / GB-month | cheaper for single-region data |
| Class A ops (writes) | ~$0.005 / 10,000 | negligible |
| Class B ops (reads) | ~$0.0004 / 10,000 | negligible |

> Prices are indicative and change over time — always confirm on the
> [Cloud Storage pricing page](https://cloud.google.com/storage/pricing) before
> running anything large.

### Comparison: AWS S3 (alternative)

If you prefer AWS instead of GCP, the same demo maps to `aws_s3_bucket` +
`aws_s3_object`:

| | GCP Cloud Storage (this demo) | AWS S3 |
|---|---|---|
| Free tier | 5 GB always free (multi-region Standard) | 5 GB Standard for **first 12 months** |
| Cheapest paid tier | ~$0.026 / GB-mo (multi-region) | ~$0.023 / GB-mo (regional, first 50 TB) |
| Requires billing | Yes (for API), $0 usage | Yes, $0 usage within free tier |

This repo ships the **GCP** version; the AWS variant is a ~30-line swap using
the same file layout (`main.tf` / `variables.tf` / `outputs.tf`).

---

## Local verification (no GCP account needed)

You can validate the whole project offline:

```bash
./scripts/verify.sh        # runs: fmt -check → init -backend=false → validate
```

Real captured output from this environment is checked in at
[`docs/validation-output.txt`](docs/validation-output.txt):

```
==> terraform fmt -check
OK: all files formatted
==> terraform validate
Success! The configuration is valid.
ALL LOCAL CHECKS PASSED (fmt + init + validate).
```

A full offline `terraform plan` (2 resources, 0 to change, 0 to destroy) is
captured at [`docs/plan-output.txt`](docs/plan-output.txt). A real
`terraform apply` requires valid GCP credentials and cannot run offline.

### Files

```
demos/terraform/
├── main.tf                    # provider + bucket + hello.txt object
├── variables.tf               # all inputs with types/validations/defaults
├── outputs.tf                 # bucket url, name, verify command
├── versions.tf                # terraform & provider version constraints
├── terraform.tfvars.example   # copy to terraform.tfvars
├── .gitignore                 # ignores state/vars, keeps lock file
├── scripts/
│   ├── verify.sh              # offline fmt + init + validate
│   └── deploy.sh              # init → plan → apply → verify → destroy
├── docs/
│   ├── validation-output.txt  # real local verification transcript
│   ├── plan-output.txt        # real terraform plan transcript
│   └── screenshots/
│       ├── README.md          # what to capture + how
│       └── placeholder.svg    # screenshot/video placeholder image
└── README.md                  # this file
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Error: No value for required variable "project_id"` | Pass `-var project_id=...` or set it in `terraform.tfvars` |
| `Error creating bucket ... 409 Already Exists` | Bucket names are globally unique — pick another `bucket_name`, or the bucket belongs to someone else |
| `Permission denied on service account` / `could not find default credentials` | Run `gcloud auth application-default login` or export `GOOGLE_CREDENTIALS` |
| `API not enabled` / `403 accessNotConfigured` | `gcloud services enable storage.googleapis.com --project <id>` |
| `terraform: command not found` | Install Terraform ≥ 1.5 (see Prerequisites) |
| Provider version drift on another machine | Commit `.terraform.lock.hcl`; run `terraform init` again |

---

## License / usage

Demo code for learning — free to copy, modify, and run in your own GCP project.
Always `terraform destroy` when you are done.
