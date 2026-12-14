"""Lab 05 — send image instances to TensorFlow Serving using REST/JSON."""
import argparse
import numpy as np
import requests

from common import load_test_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8501")
    parser.add_argument("--model-name", default="mnist")
    parser.add_argument("--version", default="", help="Optional numeric version")
    args = parser.parse_args()
    images, labels = load_test_batch(3)
    model_path = f"/v1/models/{args.model_name}"
    if args.version:
        model_path += f"/versions/{args.version}"
    url = f"{args.base_url.rstrip('/')}{model_path}:predict"
    payload = {"signature_name": "serving_default", "instances": images.tolist()}
    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()
    predictions = np.asarray(response.json()["predictions"])
    print("Endpoint:", url)
    print("True labels:", labels.tolist())
    print("Predicted:", predictions.argmax(axis=1).tolist())
    print("Probabilities:\n", np.round(predictions, 3))


if __name__ == "__main__":
    main()
