# -----------------------------------------------------------------------------
# terraform_hello — minimal "hello world" on GCP Cloud Storage
#
# Creates:
#   1. One private, uniformly-accessible Cloud Storage bucket
#   2. One small object (hello.txt) inside that bucket
#
# This is intentionally the smallest useful Terraform project: one provider,
# two resources, everything configurable through variables.tf.
# -----------------------------------------------------------------------------

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  # Bucket names must be globally unique across all of Cloud Storage.
  # If the caller does not supply one, derive a deterministic unique name
  # from the (also globally unique) project id.
  bucket_name = coalesce(var.bucket_name, "tf-hello-${var.project_id}")
}

resource "google_storage_bucket" "hello" {
  # NOTE: name is the globally-unique bucket name (not the resource id label).
  name = local.bucket_name

  location                    = var.location
  storage_class               = var.storage_class
  force_destroy               = var.force_destroy
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = var.versioning_enabled
  }

  labels = var.labels
}

resource "google_storage_bucket_object" "hello" {
  name    = "hello.txt"
  bucket  = google_storage_bucket.hello.name
  content = <<-EOT
    Hello from Terraform!
    This object was created by the demos/terraform (terraform_hello) demo.
    Bucket: ${local.bucket_name}
    Project: ${var.project_id}
  EOT
}
