# Kubernetes manifests — Offline RAG Assistant

Production manifests for the capstone's serving tier (`api.main:app`).
They mirror the runtime contract in [`docs/API.md`](../docs/API.md): port
**8000**, `GET /health` for probes, env knobs from `config.py`.

## Contents

| File | Kind(s) | Purpose |
|---|---|---|
| `kustomization.yaml` | Kustomization, Namespace | Entry point; restricted Pod Security labels |
| `namespace.yaml` | Namespace | `offline-rag` (also embedded above) |
| `configmap.yaml` | ConfigMap | All `RAG_*` env vars + offline flags |
| `deployment.yaml` | Deployment | 2 replicas, liveness/readiness/startup probes, hardened securityContext |
| `service.yaml` | Service ×2 | ClusterIP (VIP) + headless (debug DNS) |
| `hpa.yaml` | HorizontalPodAutoscaler | CPU (active) + query-rate custom metric (documented, commented) |
| `ingress.yaml` | Ingress ×2 | Public TLS + internal-only; SSE buffering off |
| `pvc.yaml` | PersistentVolumeClaim ×3 | models / data / embeddings |
| `rbac.yaml` | ServiceAccount, Role, RoleBinding | No token mount, zero rules |
| `networkpolicy.yaml` | NetworkPolicy | Default-deny; DNS-only egress (offline at L3) |
| `validate.py` + `tests/` | — | Manifest linter + unit tests |
| `requirements.txt` | — | `pyyaml`, `pytest` for the validator |

## Apply

```bash
# from capstones/offline_rag/
kubectl apply -k k8s/

# watch rollout (startupProbe allows up to 5 min for model pre-load)
kubectl -n offline-rag rollout status deploy/offline-rag-api

# smoke
kubectl -n offline-rag port-forward svc/offline-rag-api 8000:8000
curl -s localhost:8000/health
```

## Probe design (why three probes)

| Probe | Path | Rationale |
|---|---|---|
| **startup** | `/health`, 10s × 30 | Model pre-load (GGUF + FAISS) can take minutes on CPU; prevents liveness from killing a slow-but-healthy boot |
| **liveness** | `/health`, 20s × 3 | Process-level health only. `/health` returns **200 even when degraded** (per API contract) so a model failure never crash-loops the pod |
| **readiness** | `/health`, 5s × 2 | Gates Service endpoints; 503 while models load (`NOT_READY`) keeps traffic off cold pods |

## Autoscaling

- **CPU** (always on): target 70% of requests; scale-up window 60s, scale-down
  window 300s (cold start re-loads models — don't oscillate).
- **Query rate** (optional): commented `Pods` metric block. Needs
  `prometheus-adapter` + a recording rule for
  `rate(http_requests_total{job="offline-rag-api"}[2m])`. Uncomment and set
  `averageValue` from measured p95 (see HPA comments).

## Offline guarantee at the network layer

`NetworkPolicy` egress allows **DNS only**. Combined with
`HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` in the ConfigMap, a stray
download attempt fails twice: app-level and packet-level.

## Production checklist

- [ ] Replace `offline-rag-api:0.1.0` with your registry image (or `kustomize edit set image`)
- [ ] Replace `rag.example.com` + create TLS secret (`kubectl -n offline-rag create secret tls offline-rag-tls --cert=... --key=...`)
- [ ] Pin `storageClassName` in the three PVCs
- [ ] Set `RAG_PROFILE=cpu` or `gpu` (leave `auto` only if nvidia-device-plugin present)
- [ ] Populate `/models` PVC via `scripts/download_models.py` (job or init container) before first `/ask`
- [ ] Verify CNI enforces NetworkPolicy
- [ ] Tune HPA `averageUtilization` after 24h of real traffic

## Validate (no cluster required)

```bash
pip install -r k8s/requirements.txt
python k8s/validate.py          # lint + cross-reference checks, exit 0 = ok
pytest k8s/tests -q             # unit tests
```
