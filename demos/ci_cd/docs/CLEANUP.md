# Cleanup — remove everything this demo created

Follow in order. Each section is independent; skip what you never created.

## 1. Local processes / containers

```bash
cd demos/ci_cd

# stop the compose stack (keeps the image)
docker compose down

# also remove the image
docker compose down --rmi all --volumes

# kill any stray local uvicorn
pkill -f "uvicorn app.main:app" || true

# remove build cache / dangling images from this demo
docker rmi "$(docker images -q cicd-demo 2>/dev/null)" 2>/dev/null || true
docker image prune -f
```

## 2. Local Kubernetes (minikube / kind)

```bash
# delete the app
kubectl delete namespace cicd-demo --ignore-not-found=true

# delete the whole local cluster (removes everything in it)
minikube delete            # or: kind delete cluster --name <name>
```

## 3. GitHub — workflow runs & artifacts

1. Actions tab → select runs → ⋯ → *Delete workflow runs*
   (artifacts auto-expire after 90 days by default; our coverage artifact: 7 days).

## 4. GitHub Container Registry images

```bash
# via UI: Packages → <repo package → Package settings → Delete this package

# via CLI (gh):
gh api -X DELETE /user/packages/container/<repo-name>
```

Or keep the package but delete individual versions:
Packages → version → ⋯ → Delete version.

## 5. GitHub — secrets & environments

Settings → Secrets and variables → Actions:
- delete `KUBE_CONFIG_STAGING`, `KUBE_CONFIG_PRODUCTION` (if created).

Settings → Environments:
- delete `staging`, `production` (removes their scoped secrets too).

## 6. GitHub — the repository itself (full teardown)

Settings → General → *Delete this repository* (requires typing the name).
This removes workflows, packages link, and run history.

## 7. Cloud resources (only if you followed the "real cluster" path)

```bash
# EKS
eksctl delete cluster --name <name>

# GKE
gcloud container clusters delete <name> --region <region>

# AKS
az aks delete --name <name> --resource-group <rg>

# free-tier VM (Oracle/AWS/GCP) — delete the instance in the console,
# then double-check the bill/dashboard shows $0
```

## 8. Rotated credentials

If you created PATs or kubeconfigs for this demo:
- GitHub → Settings → Developer settings → Personal access tokens → **Revoke**
- Delete any `~/.kube/config` entries added only for the demo

## Verify you're back to $0

- [ ] GitHub → Settings → Billing → *Usage* shows 0 Actions minutes remaining usage (or within free quota)
- [ ] Packages list no longer shows the demo image (or is deleted)
- [ ] Cloud console billing dashboard shows $0 / no active resources
- [ ] `docker ps` shows no cicd-demo containers
- [ ] `kubectl get ns` no longer lists `cicd-demo`
- [ ] Secrets list no longer contains `KUBE_CONFIG_*`

## Keep vs delete

| Item | Safe to keep? |
|------|---------------|
| The `demos/ci_cd/` folder itself | Yes — it's just files, costs nothing |
| Git history in your repo | Yes |
| GHCR `:latest` image | Yes if public repo (free); delete if private & unused |
| Local docker images | Harmless; delete to free disk |
