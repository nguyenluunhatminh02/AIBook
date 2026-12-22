# -----------------------------------------------------------------------------
# Outputs — printed at the end of `terraform apply` and readable any time
# with `terraform output`.
# -----------------------------------------------------------------------------

output "bucket_name" {
  description = "Name of the created Cloud Storage bucket."
  value       = google_storage_bucket.hello.name
}

output "bucket_url" {
  description = "HTTPS URL of the bucket (objects are private, so this requires auth)."
  value       = google_storage_bucket.hello.url
}

output "bucket_self_link" {
  description = "API self-link of the bucket (useful for wiring into other resources)."
  value       = google_storage_bucket.hello.self_link
}

output "bucket_location" {
  description = "Region or multi-region where the bucket lives."
  value       = google_storage_bucket.hello.location
}

output "hello_object_path" {
  description = "Bucket/object path of the hello.txt object."
  value       = "${google_storage_bucket.hello.name}/${google_storage_bucket_object.hello.name}"
}

output "read_hello_command" {
  description = "Ready-to-paste command that downloads hello.txt to verify the deployment."
  value       = "gcloud storage cat gs://${google_storage_bucket.hello.name}/${google_storage_bucket_object.hello.name}"
}
