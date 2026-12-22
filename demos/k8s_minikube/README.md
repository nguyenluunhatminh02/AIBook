# k8s_minikube — Minimal Kubernetes Deployment Demo (local, free)

A complete, minimal Kubernetes deployment you can run **entirely on your laptop
for $0**: Deployment + Service + Ingress + HPA + PDB on [minikube](https://minikube.sigs.k8s.io/),
with setup, deploy, load-test and cleanup scripts.

```
Internet/localhost
        │
        ▼
┌─────────────────────── minikube (docker driver) ───────────────────────┐
│  ingress-nginx controller  ──►  Ingress "demo.local"                   │
│                                      │                                 │
│                                      ▼                                 │
│                          Service demo-app (ClusterIP :80)              │
│                            │            │            │                 │
│                            ▼            ▼            ▼                 │
│                       Pod demo-…    Pod demo-…    Pod demo-…           │
│                       (python:3.12-alpine, :8080, JSON + HTML)        │
└────────────────────────────────────────────────────────────────────────┘
```

## Contents

| Path | Purpose |
|------|---------|
| `k8s/00-namespace.yaml` | Isolated namespace `k8s-minikube-demo` |
| `k8s/10-deployment.yaml` | 3 replicas, probes, resource limits, non-root security context |
| `k8s/20-service.yaml` | ClusterIP Service :80 → pod :8080 |
| `k8s/30-ingress.yaml` | Host `demo.local` via ingress-nginx |
| `k8s/40-hpa.yaml` | Autoscale 2–5 pods at 70% CPU |
| `k8s/50-pdb.yaml` | Keep ≥2 replicas available during disruptions |
| `Dockerfile` + `app/server.py` | Tiny stdlib-only Python app (no pip installs) |
| `scripts/setup-minikube.sh` | Install kubectl/minikube if needed, start cluster, enable addons |
| `scripts/build-and-deploy.sh` | Build image in minikube, `kubectl apply` everything, wait for rollout |
| `scripts/status.sh` | Cluster/workload/log overview |
| `scripts/load-test.sh` | Concurrent load test + latency stats + pod round-robin proof |
| `scripts/cleanup.sh` | Delete resources (and optionally the whole cluster) |
| `screenshots/` | Screenshot / demo-video placeholders (see below) |

---

## Prerequisites

* **Linux or macOS** (Windows: use WSL2)
* **Docker** running (Docker Desktop, colima, or dockerd)
* ~4 GB free RAM and ~5 GB free disk for the cluster
* `curl`, `bash` (any modern version)

`kubectl` and `minikube` are installed automatically by the setup script if
missing (binaries go to `~/.local/bin`, added to `PATH` for that session).

---

## Step-by-step quickstart

### 1. Start the cluster

```bash
cd demos/k8s_minikube
./scripts/setup-minikube.sh
```

What it does: checks Docker → downloads `kubectl` + `minikube` if absent →
`minikube start --driver=docker --cpus=2 --memory=2048` → enables the
`ingress` and `metrics-server` addons. Idempotent: re-running is safe.

> First run pulls base images and can take 3–8 minutes.

### 2. Build the image and deploy

```bash
./scripts/build-and-deploy.sh
```

Builds `k8s-minikube-demo:1.0.0` **inside** minikube's docker daemon
(`minikube image build`, so no registry push/pull), applies all six manifests,
and waits for `kubectl rollout status` to succeed.

Expected output ends with a table like:

```
NAME                         READY   STATUS    RESTARTS   AGE
pod/demo-app-…               1/1     Running   0          20s   ×3
NAME                TYPE        CLUSTER-IP     PORT(S)
service/demo-app   ClusterIP   10.96.123.45   80/TCP
```

### 3. Verify it works

```bash
# a) Pod-level check via Service (port-forward, always works):
kubectl -n k8s-minikube-demo port-forward svc/demo-app 8080:80 &
curl http://127.0.0.1:8080/api/info
# → {"message":"Hello from Kubernetes!","pod":"demo-app-xxxxx", ...}

# b) Via minikube's service tunnel (Service type exposure):
minikube service demo-app -n k8s-minikube-demo --url
# open the printed URL in a browser

# c) Via Ingress (host demo.local):
minikube tunnel &          # needs sudo on Linux/macOS for the LoadBalancer IP
curl -H "Host: demo.local" http://127.0.0.1/
```

Quick cluster overview at any time:

```bash
./scripts/status.sh
```

### 4. Load test

```bash
./scripts/load-test.sh            # 500 requests, 20 concurrent (port-forward target)
./scripts/load-test.sh 2000 50    # 2000 requests, 50 concurrent
./scripts/load-test.sh --via ingress   # through demo.local ingress
```

Reports throughput, min/avg/p50/p95/p99/max latency, HTTP status breakdown,
and a 10-request round-robin check showing requests spread across all pods —
the clearest proof that Service load balancing works.

The script auto-detects `hey`, then `ab`, and falls back to a built-in
bash+curl concurrent driver, so **it runs with zero extra dependencies**.

### 5. Inspect / debug (optional)

```bash
kubectl -n k8s-minikube-demo get all
kubectl -n k8s-minikube-demo describe pod -l app=demo-app | tail -40
kubectl -n k8s-minikube-demo logs -l app=demo-app --tail=50
kubectl -n k8s-minikube-demo rollout restart deployment/demo-app   # zero-downtime restart
```

### 6. Cleanup

```bash
./scripts/cleanup.sh              # delete namespace + all demo resources (cluster stays)
./scripts/cleanup.sh --cluster    # also delete the minikube cluster
./scripts/cleanup.sh --all        # cluster + locally built images
```

Manual equivalent:

```bash
kubectl delete namespace k8s-minikube-demo
minikube delete                   # stops & removes the whole cluster
```

Nothing outside `demos/k8s_minikube/` is ever touched; cleanup only removes
Kubernetes resources and the minikube profile named `k8s-minikube-demo`.

---

## Cost estimation — this demo is $0

| Item | Cost | Notes |
|------|------|-------|
| minikube cluster (docker driver) | **$0** | Runs inside your own Docker; no cloud account, no billing |
| kubectl / minikube binaries | **$0** | Open-source, downloaded from official mirrors |
| Demo image (`python:3.12-alpine` + stdlib) | **$0** | ~50 MB, no registry account needed |
| ingress-nginx + metrics-server addons | **$0** | Bundled with minikube |
| **Total for local demo** | **$0** | Free forever, works offline after first pull |

If you later move this same manifests set to a real cloud, reference points
(current list prices, check before relying on them):

| Platform | Control plane | Nodes | Free tier / notes |
|----------|---------------|-------|-------------------|
| **GKE Autopilot** | $0 | vCPU $0.066/h, mem $0.0075/GB/h | 1 free zonal cluster management; ~$0.13/day for a 0.5-vCPU/1 GB pod — cheapest easy option |
| **GKE Standard** | $0 (zonal) | e2-small ≈ $0.033/h | 1 free zonal control plane; needs a node pool |
| **EKS** | $0.10/h (~$73/mo) | t3.small ≈ $0.021/h | Free tier covers 750 h/mo of t3/t4g.micro for 12 months; EKS itself is not free |
| **AKS** | **$0** | B2s ≈ $0.023/h | Free control plane — best free-tier managed K8s |
| **k3s / kind / minikube** | $0 | $0 | Same manifests work unchanged |

**Recommendation:** stay on minikube for development/learning (cost $0);
use **AKS** (free control plane) or **GKE Autopilot** (pay-per-pod) if you
need a real managed cluster without surprise bills. This demo's resource
requests (2 × 50 mCPU / 64 Mi) would cost well under **$0.10/day** anywhere.

---

## Screenshots / demo video (placeholders)

Recordings were not captured in this automated build. To fill in:

| File | What to capture | Suggested command |
|------|-----------------|-------------------|
| `screenshots/01-cluster-up.png` | `minikube status` + `kubectl get nodes` after setup | `./scripts/setup-minikube.sh` then screenshot the terminal |
| `screenshots/02-pods-running.png` | `kubectl -n k8s-minikube-demo get pods -o wide` (3 Running) | after `./scripts/build-and-deploy.sh` |
| `screenshots/03-app-in-browser.png` | Browser at the `minikube service --url` showing "Kubernetes demo is running ... pod demo-app-…" | `minikube service demo-app -n k8s-minikube-demo --url` |
| `screenshots/04-ingress.png` | `curl -H "Host: demo.local" http://127.0.0.1/` or browser after `minikube tunnel` | see step 3c |
| `screenshots/05-load-test.png` | Full `./scripts/load-test.sh` output with latency table + per-pod counts | see step 4 |
| `screenshots/06-scaling.png` | `kubectl get hpa -w` while load test runs (replicas 2 → 5) | `./scripts/load-test.sh 5000 100` in a second terminal |
| `demo.mp4` (placeholder) | 60–90 s screen recording of steps 1→4 | e.g. `asciinema rec demo.cast` or OBS |

Until captured, this section documents exactly what belongs there.

---

## Manifest reference (what each field teaches)

* **Deployment** — `replicas: 3`, `RollingUpdate` with `maxUnavailable: 0`
  (zero-downtime deploys), `readinessProbe`/`livenessProbe` on `/readyz`/`/healthz`,
  resource `requests`/`limits`, `POD_NAME` injected via the **downward API** so
  responses identify the answering pod, hardened `securityContext`
  (non-root, read-only root fs, all capabilities dropped).
* **Service** — `ClusterIP`, named port `http` → `targetPort: http` decouples
  service port (80) from container port (8080).
* **Ingress** — `ingressClassName: nginx`, host-based rule `demo.local`,
  `rewrite-target` annotation; requires the `ingress` addon.
* **HPA** — `autoscaling/v2`, target 70% CPU, 2–5 replicas (needs metrics-server).
* **PDB** — `minAvailable: 2` protects against voluntary evictions.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Docker daemon is not running` | Start Docker Desktop / `sudo systemctl start docker` |
| Pods stuck `ErrImageNeverPull` / `ImagePullBackOff` | Re-run `./scripts/build-and-deploy.sh` (image must be built *inside* minikube) |
| `minikube start` fails on resources | Lower `CPUS=2 MEMORY_MB=1536 ./scripts/setup-minikube.sh`, or stop other VMs |
| Ingress curl returns 502/404 | Run `minikube tunnel` and use `curl -H "Host: demo.local" http://127.0.0.1/`; check `kubectl -n ingress-nginx logs deploy/ingress-nginx-controller` |
| HPA shows `<unknown>` targets | `minikube addons enable metrics-server`, wait ~1 min |
| Port 8080 already in use (port-forward) | `PF_PORT=18081 ./scripts/load-test.sh` |
| Cluster feels slow | It's a single-node VM: raise `--cpus` in `setup-minikube.sh`, or accept it — it's a demo |
| Want a clean slate | `./scripts/cleanup.sh --all` then re-run the quickstart |

---

## Uninstall / remove everything

```bash
cd demos/k8s_minikube
./scripts/cleanup.sh --all      # namespace + cluster + images
rm -rf ~/.local/bin/kubectl ~/.local/bin/minikube   # optional: the CLI binaries
```

Your machine returns to exactly its pre-demo state (only this repo folder
`demos/k8s_minikube/` remains, and you may delete that too).
