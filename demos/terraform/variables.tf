# -----------------------------------------------------------------------------
# Input variables for terraform_hello
# Override any of them via terraform.tfvars, -var, or TF_VAR_* env vars.
# -----------------------------------------------------------------------------

variable "project_id" {
  description = "GCP project id that owns the bucket (must have billing enabled only if you exceed the free tier)."
  type        = string

  validation {
    condition     = length(var.project_id) > 0
    error_message = "project_id must not be empty."
  }
}

variable "bucket_name" {
  description = <<-EOT
    Globally unique Cloud Storage bucket name. Leave null to auto-generate
    "tf-hello-<project_id>". Bucket names may only contain lowercase letters,
    digits, dashes and dots.
  EOT
  type        = string
  default     = null
  nullable    = true

  validation {
    condition = (
      var.bucket_name == null ||
      can(regex("^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$", var.bucket_name))
    )
    error_message = "bucket_name must be 3-63 chars of lowercase letters, digits, dashes or dots, and must start/end alphanumeric."
  }
}

variable "region" {
  description = "Default resource region for the google provider (used for API routing; the bucket uses `location`)."
  type        = string
  default     = "us-central1"
}

variable "location" {
  description = <<-EOT
    Bucket location: a region (e.g. "us-central1") or a multi-region
    (e.g. "US", "EU", "ASIA"). Multi-region costs more but survives a
    whole-region outage.
  EOT
  type        = string
  default     = "US"

  validation {
    condition     = length(var.location) > 0
    error_message = "location must not be empty."
  }
}

variable "storage_class" {
  description = "Storage class: STANDARD, NEARLINE, COLDLINE or ARCHIVE."
  type        = string
  default     = "STANDARD"

  validation {
    condition     = contains(["STANDARD", "NEARLINE", "COLDLINE", "ARCHIVE"], var.storage_class)
    error_message = "storage_class must be one of STANDARD, NEARLINE, COLDLINE, ARCHIVE."
  }
}

variable "versioning_enabled" {
  description = "Enable object versioning on the bucket (recommended off for a cheap demo)."
  type        = bool
  default     = false
}

variable "force_destroy" {
  description = <<-EOT
    Allow Terraform to delete the bucket even if it still contains objects.
    Keep true for demos so `terraform destroy` always succeeds; set false in
    production so accidental destroys cannot wipe data.
  EOT
  type        = bool
  default     = true
}

variable "labels" {
  description = "Labels applied to the bucket for cost attribution / organization."
  type        = map(string)
  default = {
    environment = "demo"
    managed-by  = "terraform"
    project     = "terraform-hello"
  }
}
