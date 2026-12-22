# Screenshot / demo video placeholders

Replace these placeholders with real captures after your first deployment.

| File | What to capture | How |
|------|-----------------|-----|
| `local-api.png` | `uvicorn` running + `curl /predict` output in terminal | terminal screenshot |
| `cloud-run-console.png` | Cloud Run console page showing service `sentiment-api` with green checkmark and URL | GCP Console → Cloud Run → service |
| `predict-response.png` | Browser open at `https://sentiment-api-xxxx-uc.a.run.app/docs`, POST /predict with sample text, 200 response | browser screenshot |
| `ci-workflow.png` | GitHub Actions run page, all green (test → build → deploy jobs) | GitHub → Actions → "Deploy to Cloud Run" |
| `demo.mp4` | 30–60s walkthrough: local run → git push → CI deploy → live Cloud Run URL | screen recorder |

Capture checklist:

- [ ] Local: `python train.py && uvicorn app.main:app` + smoke test
- [ ] Docker: `docker build` + `docker run -p 8080:8080` + curl
- [ ] Cloud Run console: service detail page (URL, region, last deployed)
- [ ] Live endpoint: `/docs` interactive predict
- [ ] GitHub Actions: green pipeline run
- [ ] (Optional) 30–60s demo video
