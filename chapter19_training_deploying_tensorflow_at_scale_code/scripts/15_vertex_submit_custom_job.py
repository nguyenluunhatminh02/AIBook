"""Lab 15 — submit a Vertex AI custom training job (cloud billing may apply).

Nothing is submitted unless --execute is provided.
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--location", default="us-central1")
    parser.add_argument("--staging-bucket", required=True, help="gs://... bucket")
    parser.add_argument("--machine-type", default="n1-standard-4")
    parser.add_argument("--replica-count", type=int, default=1)
    parser.add_argument("--accelerator-type", default="", help="Optional GPU type available in your region")
    parser.add_argument("--accelerator-count", type=int, default=0)
    parser.add_argument("--deploy", action="store_true", help="Deploy the trained model to an online endpoint after training")
    parser.add_argument("--execute", action="store_true", help="Actually submit the paid cloud job")
    args = parser.parse_args()
    try:
        from google.cloud import aiplatform
    except ImportError as exc:
        raise SystemExit("Install optional cloud dependencies: pip install -r requirements-cloud.txt") from exc

    aiplatform.init(project=args.project, location=args.location, staging_bucket=args.staging_bucket)
    job = aiplatform.CustomTrainingJob(
        display_name="chapter19-mnist-training",
        script_path="scripts/14_vertex_training_task.py",
        container_uri="us-docker.pkg.dev/vertex-ai/training/tf-cpu.2-15.py310:latest",
        model_serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/tf2-cpu.2-15:latest",
        staging_bucket=args.staging_bucket,
    )
    run_args = {"replica_count": args.replica_count, "machine_type": args.machine_type}
    if args.accelerator_type and args.accelerator_count:
        run_args["accelerator_type"] = args.accelerator_type
        run_args["accelerator_count"] = args.accelerator_count
    if not args.execute:
        print("DRY RUN: configuration prepared; no cloud resource was created.")
        print("Job:", job)
        print("Run args:", run_args)
        print("Add --execute only after checking region, quotas, container compatibility, and estimated cost.")
        return
    model = job.run(**run_args)
    print("Training finished. Model:", model)
    if args.deploy:
        endpoint = model.deploy(machine_type=args.machine_type, min_replica_count=1, max_replica_count=1)
        print("Online prediction endpoint:", endpoint.resource_name)
        print("Remember to undeploy/delete cloud resources when the experiment is complete.")


if __name__ == "__main__":
    main()
