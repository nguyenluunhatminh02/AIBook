# Screenshots & demo video (placeholders)

No media was captured during the automated build of this demo. Use this
folder to store the following once you run the quickstart interactively:

| File | What to capture | When |
|------|-----------------|------|
| `01-cluster-up.png` | `minikube status` + `kubectl get nodes -o wide` | after `scripts/setup-minikube.sh` |
| `02-pods-running.png` | `kubectl -n k8s-minikube-demo get pods -o wide` showing 3/3 Running | after `scripts/build-and-deploy.sh` |
| `03-app-in-browser.png` | Browser showing "Kubernetes demo is running ... pod demo-app-…" | via `minikube service demo-app -n k8s-minikube-demo --url` |
| `04-ingress.png` | `curl -H "Host: demo.local" http://127.0.0.1/` or browser after `minikube tunnel` | README step 3c |
| `05-load-test.png` | Full `scripts/load-test.sh` output (latency table + per-pod counts) | README step 4 |
| `06-scaling.png` | `kubectl -n k8s-minikube-demo get hpa -w` while load runs (2 → 5 replicas) | concurrent with a heavy load test |
| `demo.mp4` / `demo.cast` | 60–90 s recording of steps 1 → 4 end-to-end | `asciinema rec demo.cast` or any screen recorder |

Suggested capture commands:

```bash
./scripts/setup-minikube.sh            && sleep 2   # screenshot terminal → 01
./scripts/build-and-deploy.sh          && sleep 2   # screenshot terminal → 02
minikube service demo-app -n k8s-minikube-demo --url        # open → 03
./scripts/load-test.sh                 # screenshot output  → 05
```
