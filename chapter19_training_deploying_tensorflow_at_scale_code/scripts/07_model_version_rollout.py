"""Lab 07 — compare explicit TF Serving versions and the default latest version."""
import argparse
import requests


def fetch(url):
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8501")
    parser.add_argument("--model-name", default="mnist")
    parser.add_argument("--versions", default="1,2")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    model = args.model_name
    print("Server status:", fetch(f"{base}/v1/models/{model}"))
    for version in [v.strip() for v in args.versions.split(",") if v.strip()]:
        url = f"{base}/v1/models/{model}/versions/{version}"
        try:
            print(f"Version {version}:", fetch(url))
        except requests.RequestException as exc:
            print(f"Version {version} unavailable: {exc}")
    print("\nDefault prediction URL uses the server's selected/latest version:")
    print(f"{base}/v1/models/{model}:predict")
    print("Explicit version URL:")
    print(f"{base}/v1/models/{model}/versions/1:predict")
    print("Rollback exercise: preserve version 1, remove version 2 from the model repository, then wait for TF Serving to reload.")


if __name__ == "__main__":
    main()
