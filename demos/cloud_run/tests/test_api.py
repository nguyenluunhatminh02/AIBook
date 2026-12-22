"""Unit tests for the sentiment API (run with `python -m pytest tests/ -v`)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Make sure the model exists before importing the app.
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
if not (MODEL_DIR / "sentiment_model.joblib").exists():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from train import train

    train()

from app.main import app  # noqa: E402  (import after model is guaranteed)

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert "endpoints" in r.json()


def test_model_metadata():
    r = client.get("/model")
    assert r.status_code == 200
    assert r.json()["model_type"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I absolutely love this, it works perfectly!", "positive"),
        ("Terrible, broke immediately and support ignored me.", "negative"),
        ("Amazing quality, highly recommend to everyone.", "positive"),
        ("Awful experience, complete waste of money.", "negative"),
    ],
)
def test_predict_labels(text, expected):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == expected
    assert 0.5 <= body["confidence"] <= 1.0


def test_predict_empty_text_rejected():
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 422  # pydantic min_length=1


def test_predict_missing_field_rejected():
    r = client.post("/predict", json={})
    assert r.status_code == 422
