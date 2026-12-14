"""Lab 04 — inspect TensorFlow Serving model status over its REST API."""
import argparse
import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8501")
    parser.add_argument("--model-name", default="mnist")
    args = parser.parse_args()
    url = f"{args.base_url.rstrip('/')}/v1/models/{args.model_name}"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    print(response.json())


if __name__ == "__main__":
    main()
