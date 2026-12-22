#!/usr/bin/env python3
"""Tiny demo web app for the k8s_minikube demo.

Serves a JSON payload identifying the pod that answered the request,
which makes load-balancing across replicas visible during load tests.

Stdlib only - no third-party dependencies.
"""

import json
import os
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8080"))
POD_NAME = os.environ.get("POD_NAME", "unknown")  # set via downward API
CONTAINER_NAME = os.environ.get("CONTAINER_NAME", "demo")


class Handler(BaseHTTPRequestHandler):
    server_version = "k8s-minikube-demo/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        if self.path.startswith("/healthz"):
            self._send_json(200, {"status": "ok", "pod": POD_NAME})
            return
        if self.path.startswith("/readyz"):
            self._send_json(200, {"status": "ready", "pod": POD_NAME})
            return
        if not self.path.startswith("/api/"):
            # Human-friendly landing page.
            html = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                "<title>k8s minikube demo</title></head><body style='font-family:sans-serif'>"
                "<h1>Kubernetes demo is running</h1>"
                f"<p>Answered by pod <b>{POD_NAME}</b> on {socket.gethostname()}</p>"
                "<p>Try <a href='/api/info'>/api/info</a> or "
                "<a href='/healthz'>/healthz</a></p></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        self._send_json(
            200,
            {
                "message": "Hello from Kubernetes!",
                "pod": POD_NAME,
                "container": CONTAINER_NAME,
                "hostname": socket.gethostname(),
                "namespace": os.environ.get("NAMESPACE", "unknown"),
                "path": self.path,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            payload = {"error": "invalid JSON body"}
        self._send_json(
            200,
            {
                "message": "received",
                "pod": POD_NAME,
                "received": payload,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )

    def log_message(self, fmt: str, *args) -> None:  # quieter logs
        print("%s - %s" % (self.address_string(), fmt % args), flush=True)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"k8s-minikube-demo listening on {HOST}:{PORT} (pod={POD_NAME})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
