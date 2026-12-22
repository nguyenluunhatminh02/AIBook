# Cost Estimation

**Bottom line: this demo runs at $0.00 / month** if you stay within the free
tiers below. Nothing needs a credit card.

## Line-by-line (free tier)

| Component | Free tier allowance | This demo's usage | Est. monthly cost |
|-----------|--------------------|--------------------|-------------------|
| GitHub Actions (Linux runner) | 2,000 min/month (public repos: **unlimited**) | ~4 min × ~30 runs ≈ 120 min | **$0** |
| GitHub Container Registry | 500 MB storage free (public: unlimited) | ~80 MB image × few tags | **$0** |
| GitHub Environments / secrets | free | 2 envs, 2 secrets | **$0** |
| Kubernetes (local: minikube / kind) | free, runs on your machine | 2 replicas × 128Mi limits | **$0** |
| Kubernetes (cloud) | see options below | — | **$0** if using a free option |
| Smoke-test traffic | negligible | < 100 req/run | **$0** |
| **Total** | | | **$0.00** |

Notes:
- GitHub Actions billing uses the **higher** of minutes or GB-hours; a
  `ubuntu-latest` job = 1x multiplier. Private-repo math:
  120 min × $0.008 = **$0.96** — still under the 2,000-min free quota → $0.
- GHCR bills storage and bandwidth above free limits; this demo's images are
  ~80 MB, far below 500 MB.

## Free Kubernetes options (pick one)

| Option | Cost | Notes |
|--------|------|-------|
| **minikube / kind / k3d** (local) | $0 | Best for the demo; used in this README |
| **K3s on a free-tier VM** (Oracle Cloud Always Free 4 ARM OCPU / 24 GB, AWS t2.micro 12 mo free, GCP e2-micro) | $0 | Closest to "real" K8s without a bill |
| **Google Kubernetes Engine Autopilot** | ~$0.06/hr control plane → ~$43/mo if always-on | Paid; only if you need managed prod |
| **AWS EKS** | $0.10/hr control plane → ~$73/mo + nodes | Paid |
| **Azure AKS** | control plane free; you pay nodes | Paid nodes |

Recommendation for learners: **minikube locally** + GitHub Actions free tier = $0.

## When this demo would start costing money

| Trigger | Approx. cost |
|---------|--------------|
| Private repo, >2,000 Actions min/mo | $0.008/min |
| GHCR storage > 500 MB | $0.10/GB/month |
| GHCR egress > 1 GB/month | $0.10/GB |
| Managed K8s running 24/7 (EKS example) | ~$73/mo + node EC2 |
| Domain + TLS (optional) | $0 with Cloudflare/Let's Encrypt; ~$12/yr for a .com |

## Cost-control habits built into this demo

1. **Concurrency cancel** — superseded PR runs are cancelled (no wasted minutes).
2. **`if: github.event_name != 'pull_request'`** on build — PRs never push
   images (no registry churn).
3. **Layered Docker build + GHA cache** (`cache-to: type=gha`) — rebuilds skip
   unchanged layers.
4. **Resource requests/limits** on pods — a runaway container can't consume a
   whole node.
5. **`revisionHistoryLimit: 5`** — bounded etcd/RSA history growth.
6. Production deploy requires **manual approval** — prevents accidental
   expensive/multiple prod rollouts.
