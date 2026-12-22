#!/usr/bin/env python3
"""Health check script for the RAG API container.

This script performs a lightweight health check by calling the /health endpoint.
It's used by Docker's HEALTHCHECK instruction to determine container health.

Returns:
    0 if healthy, 1 if unhealthy
"""

import sys
import urllib.request
import urllib.error
from typing import NoReturn


def check_health() -> NoReturn:
    """Check the health of the RAG API service.

    Makes a GET request to the /health endpoint and exits with appropriate code.
    """
    try:
        # Use a short timeout to fail fast
        req = urllib.request.Request(
            "http://localhost:8000/health",
            method="GET",
            headers={"User-Agent": "Docker-Healthcheck/1.0"}
        )

        with urllib.request.urlopen(req, timeout=5) as response:
            if response.status == 200:
                sys.exit(0)
            else:
                print(f"Health check failed: HTTP {response.status}", file=sys.stderr)
                sys.exit(1)

    except urllib.error.URLError as e:
        print(f"Health check failed: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Health check error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    check_health()
