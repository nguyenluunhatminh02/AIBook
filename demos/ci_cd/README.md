# CI/CD Pipeline Demo — GitHub Actions → Docker → Kubernetes

A complete, runnable reference pipeline with the four classic stages
(**Lint → Test → Build → Deploy**), environment secret management, and an
automated + manual **rollback** strategy.

```
 push / PR / manual
        │
        ▼
 ┌──────────┐   ┌──────────┐   ┌───────────────┐   ┌────────────────────┐
 │  LINT    │──▶│  TEST    │──▶│ BUILD (image) │──▶│ DEPLOY staging     │
 │  ruff    │   │  pytest  │   │ docker → GHCR │   │ (smoke test gate)  │
 └──────────┘   └──────────┘   └───────────────┘   └─────────┬──────────┘
                          failures stop the pipe             │ ok
                                                             ▼
                                                   ┌────────────────────┐
                                                   │ DEPLOY production  │
                                                   │ (approvals env)    │
                                                   │ smoke → auto-rbck  │
                                                   └────────────────────┘
```

## Repository layout

```
demos/ci_cd/
├── .github/workflows/
│   ├── ci-cd.yml                 # main pipeline: lint → test → build → deploy
│   └── rollback.yml              # manual one-click rollback (workflow_dispatch)
├── app/main.py                   # FastAPI service (4 endpoints)
├── tests/test_main.py            # 5 tests, coverage gate 80%
├── scripts/
│   ├── local_ci.sh               # run the whole pipeline locally (no GitHub needed)
│   ├── deploy.sh                 # kubectl apply + rollout wait
│   ├── rollback.sh               # 3-tier rollback strategy
│   └── smoke_test.sh             # post-deploy health gate
├── k8s/
│   ├── namespace.yaml
│   ├── deployment.yaml           # rolling update, probes, zero-downtime
│   └── service.yaml
├── Dockerfile                    # multi-stage, non-root, healthcheck
├── docker-compose.yml            # one-command local deploy
├── requirements.txt / requirements-dev.txt
├── ruff.toml                     # lint config
├── .env.example                  # template for local secrets
├── docs/
│   ├── SECRETS.md                # environment secrets management
│   ├── ROLLBACK.md               # rollback strategy deep-dive
│   ├── COST_ESTIMATION.md        # free-tier cost breakdown
│   └── CLEANUP.md                # tear everything down
└── screenshots/
    └── README.md                 # demo screenshot / video placeholder
```

---

## Quick start (tested locally, zero cloud cost)

```bash
cd demos/ci_cd

# 1. Install dev deps (once)
pip install -r requirements-dev.txt

# 2. Run ALL four pipeline stages locally
chmod +x scripts/*.sh
./scripts/local_ci.sh
```

`local_ci.sh` runs the identical stages as GitHub Actions:

| Stage | Command | Pass criteria |
|-------|---------|---------------|
| 1 Lint | `ruff check . && ruff format --check .` | 0 violations |
| 2 Test | `pytest --cov=app --cov-fail-under=80` | all green, ≥80% cov |
| 3 Build | `docker build -t cicd-demo:<ts> .` | image builds (auto-skipped if no Docker) |
| 4 Deploy | `docker compose up` + `scripts/smoke_test.sh` | `/health` returns 200 |

Manual equivalents:

```bash
ruff check . && ruff format --check .     # lint
pytest --cov=app --cov-fail-under=80 -v   # test
docker build -t cicd-demo:local .         # build
docker compose up -d --build && ./scripts/smoke_test.sh http://localhost:8010 60  # deploy
docker compose down                       # stop
```

Or run the API without Docker:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health   # {"status":"healthy"}
```

---

## Going live on GitHub (step by step)

### Step 1 — Push the code
```bash
git init
git add .
git commit -m "ci: add CI/CD pipeline demo"
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```
The `lint`, `test`, `build` jobs run automatically on every push/PR.

### Step 2 — Enable GitHub Container Registry
No extra setup: the workflow uses the built-in `GITHUB_TOKEN` with
`packages: write` permission. Images land at
`ghcr.io/<you>/<repo>:<sha12>` and `:latest`.
(For a **private** repo, set the package to "Public" or add a PAT with
`read:packages` — see `docs/SECRETS.md`.)

### Step 3 — Configure secrets (Settings → Secrets and variables → Actions)

| Secret | Required for | How to create |
|--------|--------------|---------------|
| `KUBE_CONFIG_STAGING` | staging deploy | base64 of your kubeconfig (see `docs/SECRETS.md`) |
| `KUBE_CONFIG_PRODUCTION` | production deploy | same, for prod cluster |
| `STAGING_URL` / `PRODUCTION_URL` (variables) | smoke tests | plain URLs, use Variables not Secrets |

`GITHUB_TOKEN` is automatic — never create it yourself.

### Step 4 — Create protected environments
Settings → Environments →
- **staging** — no protection (auto-deploys on every main push)
- **production** — add *Required reviewers* (1 approver) + *Wait timer: 0*
  → the deploy job pauses until a human clicks Approve.

### Step 5 — (Optional) Kubernetes target
```bash
# Local cluster for the demo (minikube or kind)
minikube start
kubectl apply -f k8s/namespace.yaml -f k8s/service.yaml -f k8s/deployment.yaml
kubectl -n cicd-demo port-forward svc/cicd-demo 8080:80
curl http://127.0.0.1:8080/health
```
Then run `./scripts/deploy.sh staging ghcr.io/<you>/<repo>:<sha>` the same way CI does.

### Step 6 — Trigger and watch
Push a commit → Actions tab → open **CI/CD Pipeline** run → you'll see the
job graph: `lint → test → build → deploy-staging → deploy-production`.

---

## Rollback strategy (summary — details in `docs/ROLLBACK.md`)

1. **Automatic**: post-deploy smoke test in `deploy-production` runs
   `scripts/rollback.sh production` and fails the build if `/health` breaks.
2. **One-click**: Actions → *Rollback Deploy* → pick environment → Run.
   Optionally type a specific image tag.
3. **kubectl-native**: `kubectl rollout undo deployment/cicd-demo -n cicd-demo`
   (enabled by `revisionHistoryLimit: 5`).
4. **Image pinning**: every deploy is tagged with the commit SHA, so any
   historical version can be redeployed exactly.

---

## Cost estimation

**Total for this demo: $0.00/month** on the free tier.
Full breakdown (GitHub Actions minutes, GHCR storage, free k8s options,
what would cost money if you scale) → **[`docs/COST_ESTIMATION.md`](docs/COST_ESTIMATION.md)**.

## Cleanup

Everything created by this demo is removable with a handful of commands —
repo secrets, environments, GHCR images, local docker objects, minikube
cluster. Step-by-step → **[`docs/CLEANUP.md`](docs/CLEANUP.md)**.

## Screenshots / demo video

Placeholder for pipeline run screenshot and screen recording:
**[`screenshots/README.md`](screenshots/README.md)**.
