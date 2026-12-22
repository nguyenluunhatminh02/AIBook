# Rollback Strategy

The demo layers four rollback mechanisms, from fastest to most manual.

## Layer 1 — Automatic (fully hands-off)

In `.github/workflows/ci-cd.yml`, the `deploy-production` job runs
**after** the rollout:

```yaml
- name: Post-deploy smoke test (triggers rollback on failure)
  if: always()
  run: |
    if ! ./scripts/smoke_test.sh "$PRODUCTION_URL" 90; then
      ./scripts/rollback.sh production
      exit 1
    fi
```

Flow: deploy → wait for K8s rollout (readiness probes) → poll `/health`
for up to 90 s → on failure automatically roll back and mark the run red.

**Why two gates?** K8s readiness only proves the pod *starts*; the smoke
test proves the *service actually works* (routes, deps, config).

## Layer 2 — One-click manual (GitHub Actions UI)

Actions → **Rollback Deploy** → *Run workflow*:

- `environment`: `staging` or `production`
- `target_revision`: leave empty → previous image; or paste any
  `ghcr.io/owner/repo:<sha12>` tag to jump to a specific version.

## Layer 3 — Script (works locally or in any shell)

```bash
./scripts/rollback.sh production                          # previous image
./scripts/rollback.sh production ghcr.io/me/repo:abc123   # specific version
```

Decision tree inside `scripts/rollback.sh`:

```
target_image given? ──yes──▶ kubectl set image api=<target>
        │ no
previous image saved by deploy.sh? ──yes──▶ kubectl set image api=<prev>
        │ no
        ▼
kubectl rollout undo   (K8s ReplicaSet history)
```

## Layer 4 — Native Kubernetes

```bash
# see history
kubectl -n cicd-demo rollout history deployment/cicd-demo

# undo to previous revision
kubectl -n cicd-demo rollout undo deployment/cicd-demo

# undo to a specific revision
kubectl -n cicd-demo rollout undo deployment/cicd-demo --to-revision=3
```

Enabled by `revisionHistoryLimit: 5` in `k8s/deployment.yaml`.

## Zero-downtime guarantees

| Setting | Value | Effect |
|---------|-------|--------|
| `strategy.rollingUpdate.maxUnavailable` | `0` | old pods keep serving until new ones pass readiness |
| `strategy.rollingUpdate.maxSurge` | `1` | at most 1 extra pod during rollout |
| `readinessProbe` | `/health` every 5s | traffic only sent to ready pods |
| `livenessProbe` | `/health` every 15s | wedged pods get restarted |
| image tag | commit SHA | every release is immutable & reproducible |

## Incident checklist

1. **Detect** — smoke test fails, alert fires, or user report.
2. **Assess** — is it deploy-related? (`kubectl -n cicd-demo get pods`, recent rollout).
3. **Roll back** — Layer 2 (UI) or Layer 3 (script). ~30 seconds.
4. **Verify** — `smoke_test.sh https://example.com 60`.
5. **Post-mortem** — keep the bad image tag for debugging; fix forward with a
   new commit (never re-tag `latest` backwards).
