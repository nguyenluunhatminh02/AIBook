# -----------------------------------------------------------------------------
# Version constraints — keep the demo reproducible across machines.
# -----------------------------------------------------------------------------

terraform {
  required_version = ">= 1.5.0"

  required_providers {
    google = {
      source  = "registry.terraform.io/hashicorp/google"
      version = ">= 5.0, < 8.0"
    }
  }
}
