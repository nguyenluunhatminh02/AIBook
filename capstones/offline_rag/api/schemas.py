"""Pydantic request/response models shared across the API surface."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# Hard schema caps. Softer, settings-driven bounds are enforced in the
# endpoint so they can change via environment variables without rebuilding
# the models.
_HARD_MAX_QUESTION_LENGTH = 10_000
_HARD_MAX_TOP_K = 50


class QueryRequest(BaseModel):
    """Payload for ``POST /query``.

    Attributes:
        question: Natural-language question to answer from the local store.
        top_k: Optional number of passages to retrieve (1..settings.max_top_k).
        include_sources: When ``false`` the response omits retrieved sources.
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=_HARD_MAX_QUESTION_LENGTH,
        description="Question to answer using the offline document store.",
        examples=["What is an offline RAG assistant?"],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=_HARD_MAX_TOP_K,
        description="Retrieval depth; defaults to RAG_DEFAULT_TOP_K when omitted.",
        examples=[4],
    )
    include_sources: bool = Field(
        default=True,
        description="Whether to include retrieved passages in the response.",
        examples=[True],
    )

    @field_validator("question")
    @classmethod
    def _strip_blank_question(cls, value: str) -> str:
        """Reject whitespace-only questions after stripping."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class Source(BaseModel):
    """A single retrieved passage backing the answer.

    Attributes:
        document_id: Stable identifier of the source document.
        title: Document title when available.
        snippet: Text excerpt actually used for generation.
        score: Retrieval similarity score in ``[0, 1]``.
        rank: 1-based rank in the retrieval order.
        page: Optional page number for paginated sources.
        metadata: Free-form source metadata (path, section, ...).
    """

    document_id: str = Field(..., description="Identifier of the source document.")
    title: str | None = Field(default=None, description="Document title.")
    snippet: str = Field(..., description="Excerpt used to ground the answer.")
    score: float = Field(..., ge=0.0, le=1.0, description="Similarity score.")
    rank: int = Field(..., ge=1, description="1-based retrieval rank.")
    page: int | None = Field(default=None, description="Page number if known.")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Extra source metadata."
    )


class QueryResponse(BaseModel):
    """Answer produced by ``POST /query``.

    Attributes:
        answer: Generated answer text.
        question: Echo of the normalized question.
        sources: Retrieved passages (empty when ``include_sources=false``).
        top_k: Retrieval depth actually used.
        cached: ``true`` when served from the response cache.
        latency_ms: Milliseconds the pipeline spent generating this answer.
        request_id: Correlation id also returned in the ``X-Request-ID`` header.
    """

    answer: str = Field(..., description="Generated answer.")
    question: str = Field(..., description="Normalized question echo.")
    sources: list[Source] = Field(
        default_factory=list, description="Retrieved supporting passages."
    )
    top_k: int = Field(..., ge=1, description="Retrieval depth used.")
    cached: bool = Field(
        default=False,
        description="Whether the response was served from the cache.",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Pipeline generation time in milliseconds.",
    )
    request_id: str | None = Field(
        default=None, description="Correlation id for this request."
    )


class PipelineHealth(BaseModel):
    """Pipeline readiness details.

    Attributes:
        ready: ``true`` when a pipeline instance is loaded and callable.
        name: Pipeline class name when available.
        error: Load-time error message when not ready.
        info: Extra health payload reported by the pipeline itself.
    """

    ready: bool
    name: str | None = None
    error: str | None = None
    info: dict[str, Any] = Field(default_factory=dict)


class CacheHealth(BaseModel):
    """Response-cache status.

    Attributes:
        enabled: Whether caching is turned on.
        size: Entries currently held.
        hits: Cumulative cache hits.
        misses: Cumulative cache misses.
        ttl_seconds: Configured time-to-live.
    """

    enabled: bool
    size: int
    hits: int
    misses: int
    ttl_seconds: float


class HealthResponse(BaseModel):
    """Payload for ``GET /health``.

    Attributes:
        status: ``ok`` when the pipeline is ready, ``degraded`` otherwise.
        version: Application version.
        uptime_seconds: Seconds since the app instance was created.
        pipeline: Pipeline readiness details.
        cache: Response-cache status.
        docs_url: Interactive docs URL, or ``null`` when disabled.
    """

    status: Literal["ok", "degraded"]
    version: str
    uptime_seconds: float
    pipeline: PipelineHealth
    cache: CacheHealth
    docs_url: str | None = None


class LatencyStats(BaseModel):
    """Latency summary in milliseconds.

    Attributes:
        count: Number of recorded samples.
        avg: Arithmetic mean.
        p95: 95th percentile (linear interpolation).
        max: Maximum sample.
    """

    count: int = 0
    avg: float = 0.0
    p95: float = 0.0
    max: float = 0.0


class MetricsResponse(BaseModel):
    """Payload for ``GET /metrics?format=json``.

    Attributes:
        uptime_seconds: Seconds since the app instance was created.
        requests_total: All HTTP requests observed by the middleware.
        requests_failed: Requests that finished with status >= 400.
        query_total: ``/query`` invocations (cache hits included).
        query_cached: ``/query`` responses served from cache.
        cache_hits: Response-cache hits.
        cache_misses: Response-cache misses.
        cache_hit_rate: ``hits / (hits + misses)`` in ``[0, 1]``.
        cache_size: Entries currently held by the cache.
        request_latency_ms: End-to-end request latency stats.
        pipeline_latency_ms: Pipeline-only latency stats for ``/query``.
        pipeline: Snapshot of pipeline readiness/counters, if any.
    """

    uptime_seconds: float
    requests_total: int
    requests_failed: int
    query_total: int
    query_cached: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    cache_size: int
    request_latency_ms: LatencyStats
    pipeline_latency_ms: LatencyStats
    pipeline: dict[str, Any] | None = None


class ErrorBody(BaseModel):
    """Standard error envelope returned by every failure path.

    Attributes:
        error: Stable machine-readable error code.
        message: Human-readable summary.
        detail: Optional extra context.
        request_id: Correlation id for the failed request.
    """

    error: str
    message: str | None = None
    detail: str | list[dict[str, Any]] | None = None
    request_id: str | None = None
