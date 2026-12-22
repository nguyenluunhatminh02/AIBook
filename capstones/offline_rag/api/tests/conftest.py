"""Shared pytest fixtures for the RAG API test suite."""

from __future__ import annotations

import sys
from pathlib import Path

# Make the ``api`` package importable when pytest runs from anywhere:
# tests/ -> api/ -> offline_rag/ (the directory that contains ``api``).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from api.config import Settings
from api.main import create_app
from api.pipeline import StubRAGPipeline
from fastapi.testclient import TestClient


@pytest.fixture
def settings() -> Settings:
    """Default settings with an empty environment (no host env leakage)."""
    return Settings.from_env({})


@pytest.fixture
def pipeline() -> StubRAGPipeline:
    """Fresh deterministic stub pipeline per test."""
    return StubRAGPipeline()


@pytest.fixture
def app(settings: Settings, pipeline: StubRAGPipeline):
    """Application wired with explicit settings and stub pipeline."""
    return create_app(settings=settings, pipeline=pipeline)


@pytest.fixture
def client(app):
    """TestClient that runs the lifespan (pipeline already injected)."""
    with TestClient(app) as test_client:
        yield test_client
