"""Lab 16 — Vertex AI hyperparameter tuning job (cloud billing may apply).

The worker entry point is scripts/14_vertex_training_task.py. The code uses
Vertex AI's Bayesian hyperparameter tuning service, as discussed in the book.
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--location", default="us-central1")
    parser.add_argument("--staging-bucket", required=True)
    parser.add_argument("--max-trials", type=int, default=12)
    parser.add_argument("--parallel-trials", type=int, default=2)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        from google.cloud import aiplatform
        from google.cloud.aiplatform import hyperparameter_tuning as hpt
    except ImportError as exc:
        raise SystemExit("Install optional cloud dependencies: pip install -r requirements-cloud.txt") from exc

    aiplatform.init(project=args.project, location=args.location, staging_bucket=args.staging_bucket)
    trial_job = aiplatform.CustomJob.from_local_script(
        display_name="chapter19-hpt-trial",
        script_path="scripts/14_vertex_training_task.py",
        container_uri="us-docker.pkg.dev/vertex-ai/training/tf-cpu.2-15.py310:latest",
        staging_bucket=args.staging_bucket,
    )
    tuning_job = aiplatform.HyperparameterTuningJob(
        display_name="chapter19-mnist-hyperparameter-search",
        custom_job=trial_job,
        metric_spec={"accuracy": "maximize"},
        parameter_spec={
            "learning_rate": hpt.DoubleParameterSpec(min=1e-4, max=1e-2, scale="log"),
            "hidden_units": hpt.IntegerParameterSpec(min=64, max=256, scale="linear"),
            "optimizer": hpt.CategoricalParameterSpec(["adam", "nadam"]),
        },
        max_trial_count=args.max_trials,
        parallel_trial_count=args.parallel_trials,
    )
    if not args.execute:
        print("DRY RUN: no Vertex AI HPT job was started.")
        print("Job definition:", tuning_job)
        print("Add --execute after reviewing expected trial count and cloud cost.")
        return
    tuning_job.run()
    print("Tuning job state:", tuning_job.state)
    print("Trial results:", tuning_job.trials)


if __name__ == "__main__":
    main()
