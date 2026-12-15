# Dependency Profiles

This directory consolidates the 74 chapter-level `requirements.txt` files into five reusable profiles.
The profiles are additive — each one builds on the previous layer so you only install what a chapter actually needs.

> **The chapter-level `requirements.txt` files remain authoritative per-chapter.**
> Profiles here are a convenience for bootstrapping an environment; when a chapter pins a tighter version or adds an optional extra, the chapter file wins.

## Profiles

| Profile | File | Covers |
|---------|------|--------|
| **core** | `core.txt` | numpy, pandas, scikit-learn, matplotlib, joblib — the scientific stack shared by every chapter |
| **tensorflow** | `tensorflow.txt` | core + TensorFlow >= 2.15 (Keras is bundled inside `tf.keras` since TF 2.16) |
| **pytorch-hf** | `pytorch-hf.txt` | core + PyTorch >= 2.1, Hugging Face `transformers` >= 4.40, `datasets` >= 2.18 |
| **rl** | `rl.txt` | core + Gymnasium >= 0.29 (classic-control by default; box2d/atari are opt-in extras) |
| **cloud** | `cloud.txt` | tensorflow + Google Cloud AI Platform, Cloud Storage, gcsfs; notes on TensorFlow Serving |

## Python support matrix

All profiles are tested against **Python 3.10, 3.11, and 3.12**.

- Python 3.10 — minimum supported; required by TensorFlow >= 2.15 and PyTorch >= 2.1.
- Python 3.11 — recommended default; best compatibility across all profiles.
- Python 3.12 — supported; some optional extras (e.g. older `box2d-py`) may need a newer wheel.
- Python 3.9 and below — not supported by the lower bounds declared here.

## One-line install examples

```bash
# Core scientific stack (chapters 2-9)
pip install -r requirements/core.txt

# TensorFlow / Keras labs (chapters 10-15, 17, 19)
pip install -r requirements/tensorflow.txt

# PyTorch + Hugging Face labs
pip install -r requirements/pytorch-hf.txt

# Reinforcement learning (chapter 18)
pip install -r requirements/rl.txt

# Cloud / Vertex AI labs (chapter 19 cloud sections)
pip install -r requirements/cloud.txt
```

For a fully isolated environment, combine with a venv:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements/tensorflow.txt
```

## Notes

- `tensorflow-serving-api` is commented out in `cloud.txt` because its version must match the TF Serving server you deploy against (x.y must match). Install it explicitly when you need the gRPC client.
- Gymnasium extras (`box2d`, `atari`) are commented out in `rl.txt` — uncomment only the environments the lab actually uses.
- When a chapter's own `requirements.txt` pins a tighter upper bound (e.g. `tensorflow>=2.15,<2.19`), prefer the chapter file for that chapter.
