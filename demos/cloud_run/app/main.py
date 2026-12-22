"""FastAPI service: sentiment analysis API served on Google Cloud Run.

Endpoints
---------
GET  /health   -> liveness/readiness probe payload
GET  /         -> service metadata
POST /predict  -> {"text": "..."} -> {"label", "confidence", ...}
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "model"))
MODEL_PATH = MODEL_DIR / "sentiment_model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

# Loaded once at cold start, reused for every warm request.
# SECURITY: joblib/pickle can execute arbitrary code on load. We only ever
# load `model/sentiment_model.joblib`, which is produced by `train.py` inside
# this same repo / Docker build (trusted, self-generated artifact) — never a
# file fetched from the internet or an untrusted source.
_pipeline: Any = None
_metadata: dict = {}


def load_model() -> None:
    """Load the model artifact (idempotent)."""
    global _pipeline, _metadata
    if _pipeline is not None:
        return
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model artifact not found at {MODEL_PATH}. "
            "Run `python train.py` first (the Docker build does this automatically)."
        )
    _pipeline = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        _metadata = json.loads(METADATA_PATH.read_text())


@asynccontextmanager
async def lifespan(application: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Sentiment Analysis API",
    description="Tiny TF-IDF + Logistic Regression sentiment model deployed on Cloud Run.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class PredictResponse(BaseModel):
    label: str
    confidence: float
    text_length: int


@app.get("/health")
def health() -> dict:
    # Lazy load: works even if the server never ran lifespan startup
    # (e.g. FastAPI TestClient used without a context manager).
    load_model()
    return {
        "status": "ok",
        "model_loaded": _pipeline is not None,
        "model": _metadata.get("model_type", "unknown"),
    }


@app.get("/")
def root() -> dict:
    load_model()
    return {
        "service": "sentiment-analysis-api",
        "endpoints": ["/health", "/predict", "/model"],
        "docs": "/docs",
        "platform": "Google Cloud Run",
        "model": _metadata,
    }


@app.get("/model")
def model_info() -> dict:
    load_model()
    if not _metadata:
        raise HTTPException(status_code=503, detail="Model metadata unavailable")
    return _metadata


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    load_model()
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    proba = _pipeline.predict_proba([req.text])[0]
    classes = list(_pipeline.classes_)  # [0, 1]
    best_idx = int(proba.argmax())
    label = "positive" if classes[best_idx] == 1 else "negative"
    return PredictResponse(
        label=label,
        confidence=round(float(proba[best_idx]), 4),
        text_length=len(req.text),
    )
