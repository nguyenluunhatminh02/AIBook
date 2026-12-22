# Secrets & Environment Management

## Principles used in this demo

1. **No secret ever lives in the repo.** `.env` is git-ignored; `.env.example`
   documents the names only.
2. **Prefer built-in credentials.** The build job pushes to GHCR with the
   workflow's own `GITHUB_TOKEN` — zero secrets to create.
3. **Separate secrets per environment.** Staging and production each get their
   own kubeconfig secret, so a leaked staging credential cannot touch prod.
4. **Secrets are environment-scoped when possible.** GitHub *Environments*
   let you attach different secret values to `staging` vs `production`.
5. **Least privilege.** The workflow declares `permissions:` explicitly
   (`contents: read`, `packages: write` only on the build job).

## Where each value is used

| Name | Type | Used by | Purpose |
|------|------|---------|---------|
| `GITHUB_TOKEN` | automatic | `build` job | push image to ghcr.io |
| `KUBE_CONFIG_STAGING` | repo/environment secret | `deploy-staging` | kubectl access to staging |
| `KUBE_CONFIG_PRODUCTION` | environment secret (prod only) | `deploy-production` | kubectl access to prod |
| `STAGING_URL` | environment *variable* | smoke test | health-check base URL |
| `PRODUCTION_URL` | environment *variable* | smoke test | health-check base URL |

Variables (not secrets) are used for URLs — they don't need masking and are
visible in logs, which is fine and cheaper to debug.

## Creating the kubeconfig secret

```bash
# base64-encode your kubeconfig (single line)
echo -n "$(cat ~/.kube/config)" | base64 -w0   # Linux
echo -n "$(cat ~/.kube/config)" | base64      # macOS
```

Then in GitHub: **Settings → Secrets and variables → Actions → New repository
secret**, name it `KUBE_CONFIG_STAGING`, paste the base64 string.

The workflow decodes it via `azure/k8s-set-context@v3`.

### Better production alternative (OIDC — no long-lived secret)

For a real cluster (EKS/GKE/AKS) replace the kubeconfig secret with
short-lived OIDC tokens:

```yaml
permissions:
  id-token: write   # request OIDC token
  contents: read
steps:
  - uses: aws-actions/configure-aws-credentials@v4
    with:
      role-to-assume: arn:aws:iam::123456789012:role/gha-deployer
      aws-region: ap-southeast-1
```
Cost: free. Benefit: nothing to rotate, token lives ~15 min.

## Local secrets

```bash
cp .env.example .env    # then edit values
chmod 600 .env
```
`.env` is in `.gitignore`. `docker-compose.yml` reads it automatically.

## Rotating a secret

1. Create the new credential (new PAT / new kubeconfig).
2. Update the value in GitHub Secrets (Settings → Secrets → Edit).
3. Re-run the last workflow run (Actions → ⋯ → Re-run failed jobs).
4. Revoke the old credential.

Rotation cadence recommendation: kubeconfigs every 90 days, PATs every 90 days
or immediately on suspected leak.

## What NOT to do (common mistakes)

- ❌ `echo $MY_SECRET` in a run step (shows up in logs; use `::add-mask::` if unavoidable)
- ❌ Committing `.env`, `kubeconfig`, or `*.pem`
- ❌ Using one kubeconfig for staging AND production
- ❌ Putting secrets in workflow YAML directly (`env: PASSWORD: hunter2`)
- ❌ `pull_request_target` + `checkout` of untrusted PR code (secret exfiltration)
