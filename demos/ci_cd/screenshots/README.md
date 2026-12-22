# Screenshots / Demo Video Placeholder

Drop the following files here to complete the demo evidence. Filenames are
fixed so the README can link to them directly.

## Required captures

| File | What to capture | How |
|------|-----------------|-----|
| `pipeline-run.png` | GitHub Actions run showing all 4 stages green (lint → test → build → deploy) | Actions tab → click a run → screenshot the job graph |
| `local-ci.png` | Terminal output of `./scripts/local_ci.sh` ending with `RESULT: SUCCESS` | run the script, screenshot the summary |
| `smoke-test.png` | `curl http://localhost:8010/health` returning `{"status":"healthy"}` after deploy | with the stack up |
| `rollback.png` | *Rollback Deploy* workflow completing after a failed deploy | Actions → Rollback Deploy → Run workflow |
| `demo-video.mp4` (optional) | 30–60 s screen recording: push commit → watch pipeline → hit an endpoint | `asciinema` / OBS / macOS Cmd+Shift+5 |

## How to record a terminal video cheaply

```bash
# asciinema + agg (free, gif/mp4)
asciinema rec -c "./scripts/local_ci.sh" demo.cast
agg demo.cast demo.gif
```

## Status

- [ ] `pipeline-run.png`
- [ ] `local-ci.png`
- [ ] `smoke-test.png`
- [ ] `rollback.png`
- [ ] `demo-video.mp4`

> Placeholder: no screenshots are committed with the source demo so the
> repository stays text-only and diff-friendly. Add the files above before
> publishing a tutorial that references them.
