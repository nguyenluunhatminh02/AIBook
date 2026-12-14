"""Lab 20 — invoke an already-deployed Vertex AI endpoint for online prediction."""
import argparse
import numpy as np
from common import load_test_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--location", default="us-central1")
    parser.add_argument("--endpoint-id", required=True)
    args = parser.parse_args()
    try:
        from google.cloud import aiplatform
    except ImportError as exc:
        raise SystemExit("Install optional cloud dependencies: pip install -r requirements-cloud.txt") from exc
    aiplatform.init(project=args.project, location=args.location)
    endpoint = aiplatform.Endpoint(args.endpoint_id)
    images, labels = load_test_batch(3)
    response = endpoint.predict(instances=images.tolist())
    probabilities = np.asarray(response.predictions)
    print("True labels:", labels.tolist())
    print("Predicted:", probabilities.argmax(axis=1).tolist())
    print("Probabilities:", np.round(probabilities, 3))


if __name__ == "__main__":
    main()
