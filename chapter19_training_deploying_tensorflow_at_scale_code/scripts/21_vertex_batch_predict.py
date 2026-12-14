"""Lab 21 — submit a Vertex AI batch prediction job from a GCS JSONL input.

The input file must contain one JSON prediction instance per line, formatted
for the deployed model's serving signature. This is a cloud operation and may
incur charges; the script prints a plan unless --execute is supplied.
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--location", default="us-central1")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--input-uri", required=True, help="gs://bucket/path/input.jsonl")
    parser.add_argument("--output-uri", required=True, help="gs://bucket/path/output/")
    parser.add_argument("--machine-type", default="n1-standard-4")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        from google.cloud import aiplatform
    except ImportError as exc:
        raise SystemExit("Install optional cloud dependencies: pip install -r requirements-cloud.txt") from exc
    aiplatform.init(project=args.project, location=args.location)
    model = aiplatform.Model(args.model_id)
    if not args.execute:
        print("DRY RUN: no batch prediction job was created.")
        print("Model:", args.model_id)
        print("Input:", args.input_uri)
        print("Output:", args.output_uri)
        print("Add --execute only after reviewing the data format and cloud cost.")
        return
    job = model.batch_predict(
        job_display_name="chapter19-mnist-batch-prediction",
        gcs_source=args.input_uri,
        gcs_destination_prefix=args.output_uri,
        machine_type=args.machine_type,
        instances_format="jsonl",
        predictions_format="jsonl",
        sync=True,
    )
    print("Batch prediction job:", job.resource_name)


if __name__ == "__main__":
    main()
