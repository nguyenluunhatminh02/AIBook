#!/usr/bin/env python3
"""Tiny demo web app for the AWS ECS Fargate deployment demo.

Standard library only — no pip install required.

Routes:
  GET /          -> HTML status page
  GET /health    -> 200 {"status":"ok", ...}   (ELB health check target)
  GET /api/info  -> 200 JSON with version/uptime/host/container metadata

Container metadata is read from the ECS Task Metadata Endpoint v4 when the
task runs on ECS/Fargate (ECS_CONTAINER_METADATA_URI_V4). Locally those
fields are simply absent.
"""

import json
import os
import socket
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP_NAME = "aws-ecs-demo"
VERSION = os.environ.get("APP_VERSION", "1.0.0")
PORT = int(os.environ.get("PORT", "8080"))
STARTED_AT = time.time()

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{app} v{version}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    margin: 0; padding: 2.5rem 1.5rem; display: flex; justify-content: center;
    background: #0b1220; color: #e6edf3;
  }}
  main {{ max-width: 42rem; width: 100%; }}
  .badge {{
    display: inline-block; background: #16324f; color: #7cc4ff;
    border: 1px solid #2b5278; border-radius: 999px;
    padding: .25rem .75rem; font-size: .8rem; letter-spacing: .04em;
  }}
  h1 {{ font-size: 2rem; margin: .75rem 0 .25rem; }}
  p.sub {{ color: #9fb0c3; margin-top: 0; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1.5rem; font-size: .95rem; }}
  td, th {{ text-align: left; padding: .55rem .4rem; border-bottom: 1px solid #22303f; }}
  th {{ color: #9fb0c3; font-weight: 600; width: 40%; }}
  code {{ background: #141d2b; padding: .1rem .4rem; border-radius: 4px; }}
</style>
</head>
<body>
<main>
  <span class="badge">DEPLOYED ON AWS ECS FARGATE</span>
  <h1>{app} <span style="color:#9fb0c3">v{version}</span></h1>
  <p class="sub">If you can read this, the container is healthy behind the Application Load Balancer.</p>
  <table>
    <tr><th>Host</th><td><code>{host}</code></td></tr>
    <tr><th>Uptime</th><td><code>{uptime}</code></td></tr>
    <tr><th>Container</th><td><code>{container}</code></td></tr>
    <tr><th>Task ARN</th><td><code>{task}</code></td></tr>
    <tr><th>Cluster</th><td><code>{cluster}</code></td></tr>
    <tr><th>Endpoints</th><td><code>/health</code> &middot; <code>/api/info</code></td></tr>
  </table>
</main>
</body>
</html>
"""


def _fetch_json(url, timeout=1.0):
    """Best-effort JSON GET; returns None on any failure."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def container_metadata():
    """ECS Task Metadata Endpoint v4 info, if available (empty dict locally)."""
    base = os.environ.get("ECS_CONTAINER_METADATA_URI_V4")
    if not base:
        return {}
    task = _fetch_json(f"{base}/task") or {}
    container = _fetch_json(f"{base}") or {}
    return {
        "taskArn": task.get("TaskARN"),
        "clusterArn": task.get("Cluster"),
        "launchType": task.get("LaunchType"),
        "memory": task.get("Memory"),
        "cpu": task.get("Cpu"),
        "containerName": container.get("Name"),
        "image": container.get("Image"),
        "knownStatus": container.get("KnownStatus"),
    }


def uptime_str():
    secs = int(time.time() - STARTED_AT)
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s"


def info_payload():
    meta = container_metadata()
    return {
        "app": APP_NAME,
        "version": VERSION,
        "host": socket.gethostname(),
        "uptimeSeconds": int(time.time() - STARTED_AT),
        "serverTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "port": PORT,
        "ecs": meta,
        "endpoints": ["/", "/health", "/api/info"],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = f"{APP_NAME}/{VERSION}"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} - {fmt % args}", flush=True)

    def _send(self, code, body, content_type):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/health":
            payload = {
                "status": "ok",
                "app": APP_NAME,
                "version": VERSION,
                "uptimeSeconds": int(time.time() - STARTED_AT),
            }
            self._send(200, json.dumps(payload) + "\n", "application/json")
        elif path == "/api/info":
            self._send(200, json.dumps(info_payload(), indent=2) + "\n", "application/json")
        elif path == "/":
            meta = container_metadata()
            html = PAGE.format(
                app=APP_NAME,
                version=VERSION,
                host=socket.gethostname(),
                uptime=uptime_str(),
                container=meta.get("containerName") or "local",
                task=(meta.get("taskArn") or "-").split("/")[-1],
                cluster=(meta.get("clusterArn") or "-").split("/")[-1],
            )
            self._send(200, html, "text/html; charset=utf-8")
        else:
            self._send(404, json.dumps({"error": "not found", "path": path}) + "\n",
                       "application/json")


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"{app_label()} listening on :{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def app_label():
    return f"{APP_NAME} v{VERSION}"


if __name__ == "__main__":
    main()
