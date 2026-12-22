"""FastAPI dependencies for request handling and service injection."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import Request, Response

from .cache import TTLCache
from .config import Settings
from .errors import PipelineUnavailableError
from .metrics import MetricsRegistry
from .pipeline import RAGPipeline
from .schemas import QueryRequest


def get_request_id(request: Request) -> str:
    """Extract or generate a correlation id for the request.

    Checks ``X-Request-ID`` header first, falling back to a fresh UUID4.
    """
    header_value = request.headers.get("X-Request-ID")
    if header_value and header_value.strip():
        return header_value.strip()
    return str(uuid.uuid4())


def attach_request_id(request: Request, response: Response, request_id: str) -> None:
    """Echo the request id back in the response header."""
    response.headers["X-Request-ID"] = request_id


def validate_query_request(
    payload: QueryRequest, settings: Settings
) -> tuple[str, int]:
    """Apply settings-driven bounds to the validated payload.

    Returns:
        Tuple of (normalized_question, effective_top_k).

    Raises:
        InvalidRequestError: If the question exceeds the configured length or
            top_k exceeds the configured maximum.
    """
    from .errors import InvalidRequestError

    question = payload.question.strip()
    if len(question) > settings.max_question_length:
        raise InvalidRequestError(
            f"question exceeds maximum length of {settings.max_question_length} "
            f"characters (got {len(question)})",
        )

    top_k = payload.top_k if payload.top_k is not None else settings.default_top_k
    if top_k > settings.max_top_k:
        raise InvalidRequestError(
            f"top_k exceeds maximum of {settings.max_top_k} (got {top_k})",
        )
    if top_k < 1:
        raise InvalidRequestError(f"top_k must be >= 1 (got {top_k})")

    return question, top_k


def build_cache_key(question: str, top_k: int, include_sources: bool) -> str:
    """Construct a deterministic cache key from query parameters."""
    return f"{question}|{top_k}|{include_sources}"


def get_pipeline(request: Request) -> RAGPipeline:
    """Retrieve the pipeline instance from app state.

    Raises:
        PipelineUnavailableError: If the pipeline was not loaded at startup.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise PipelineUnavailableError(
            "RAG pipeline is not initialized. Check startup logs.",
        )
    return pipeline


def get_cache(request: Request) -> TTLCache[dict[str, Any]] | None:
    """Retrieve the response cache from app state, or None if disabled."""
    return getattr(request.app.state, "cache", None)


def get_metrics(request: Request) -> MetricsRegistry:
    """Retrieve the metrics registry from app state."""
    return request.app.state.metrics


def get_app_settings(request: Request) -> Settings:
    """Retrieve the settings singleton from app state."""
    return request.app.state.settings
