"""FastAPI application exposing the offline RAG pipeline.

Endpoints:
    * ``POST /query`` -- answer a question with retrieved sources.
    * ``GET  /health`` -- liveness/readiness probe (503 when degraded).
    * ``GET  /metrics`` -- JSON or Prometheus metrics.
    * ``GET  /docs``, ``/redoc``, ``/openapi.json`` -- OpenAPI documentation.

Run from ``capstones/offline_rag``::

    uvicorn api.main:app --host 0.0.0.0 --port 8000

Configuration is read from ``RAG_*`` environment variables (see
:mod:`api.config`). The pipeline is loaded lazily during startup from
``RAG_PIPELINE_TARGET`` (``"stub"`` or ``module:attr``).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Query, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .cache import TTLCache
from .config import APP_VERSION, Settings, get_settings
from .errors import (
    PipelineExecutionError,
    PipelineUnavailableError,
    RAGAPIError,
)
from .metrics import MetricsRegistry
from .pipeline import PipelineResult, RAGPipeline, load_pipeline
from .schemas import (
    CacheHealth,
    ErrorBody,
    HealthResponse,
    LatencyStats,
    MetricsResponse,
    PipelineHealth,
    QueryRequest,
    QueryResponse,
    Source,
)

logger = logging.getLogger("rag_api")

TAGS_META: list[dict[str, str]] = [
    {
        "name": "rag",
        "description": "Question answering over the local document store.",
    },
    {
        "name": "ops",
        "description": "Health, metrics and operational probes.",
    },
]

API_DESCRIPTION = """\
Offline RAG assistant HTTP service.

* **POST /query** -- answer a question; responses may be cached.
* **GET /health** -- returns `200` when the pipeline is ready, `503` otherwise.
* **GET /metrics** -- JSON counters/latency, or Prometheus text via
  `?format=prometheus`.

All failures share the same envelope: `{"error": ..., "message": ...,
"detail": ..., "request_id": ...}`. Every response carries an
`X-Request-ID` header for correlation.
"""

_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    422: {
        "model": ErrorBody,
        "description": "Request validation failed.",
    },
    502: {
        "model": ErrorBody,
        "description": "The RAG pipeline raised while answering.",
    },
    503: {
        "model": ErrorBody,
        "description": "The RAG pipeline is unavailable.",
    },
}


def _configure_logging(level: str) -> None:
    """Configure root logging once, respecting the configured level."""
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def _pipeline_info(pipeline: RAGPipeline | None) -> dict[str, Any]:
    """Best-effort health payload from a pipeline's optional ``health()``."""
    if pipeline is None:
        return {}
    health_fn = getattr(pipeline, "health", None)
    if not callable(health_fn):
        return {}
    try:
        info = health_fn()
    except Exception as exc:  # noqa: BLE001 - health must never crash /health
        logger.exception("Pipeline health() raised")
        return {"health_error": "pipeline_health_check_failed"}
    return info if isinstance(info, dict) else {"info": str(info)}


def _normalize_result(result: Any, top_k: int) -> PipelineResult:
    """Coerce a pipeline return value into :class:`PipelineResult`.

    Accepts either a :class:`PipelineResult` or any duck-typed object with
    ``answer``/``sources`` attributes.

    Raises:
        PipelineExecutionError: If the result is structurally invalid.
    """
    if isinstance(result, PipelineResult):
        answer = result.answer
        raw_sources = result.sources
    else:
        answer = getattr(result, "answer", None)
        raw_sources = getattr(result, "sources", None) or []
    if not isinstance(answer, str) or not answer:
        raise PipelineExecutionError(
            "Pipeline returned an invalid result (missing 'answer').",
        )
    sources: list[Source] = []
    for item in list(raw_sources)[:top_k]:
        if isinstance(item, Source):
            sources.append(item)
            continue
        try:
            sources.append(Source.model_validate(item))
        except Exception:  # noqa: BLE001 - convert to 502, keep detail generic
            raise PipelineExecutionError(
                "Pipeline returned an invalid source entry.",
            ) from None
    return PipelineResult(answer=answer, sources=sources)


def create_app(
    settings: Settings | None = None,
    pipeline: RAGPipeline | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Application settings; loaded from the environment when
            omitted. Tests usually pass explicit settings for isolation.
        pipeline: Ready-to-use RAG pipeline. When omitted, the pipeline is
            loaded during startup from ``settings.pipeline_target``. A load
            failure never crashes the process: ``/health`` reports degraded
            and ``/query`` returns 503.

    Returns:
        Configured :class:`fastapi.FastAPI` instance.
    """
    settings = settings or get_settings()
    _configure_logging(settings.log_level)

    metrics = MetricsRegistry()
    cache: TTLCache[dict[str, Any]] | None = (
        TTLCache(
            max_entries=settings.cache_max_entries,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        if settings.cache_enabled
        else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Load the pipeline at startup; degrade instead of crashing."""
        app.state.started_at = time.time()
        app.state.pipeline_error = None
        if app.state.pipeline is None:
            try:
                app.state.pipeline = load_pipeline(settings)
                logger.info(
                    "RAG pipeline loaded: %s",
                    type(app.state.pipeline).__name__,
                )
            except RAGAPIError as exc:
                app.state.pipeline_error = exc.message
                logger.error("RAG pipeline unavailable: %s", exc.message)
            except Exception:  # noqa: BLE001 - never crash startup
                app.state.pipeline_error = "pipeline_load_failed"
                logger.exception("Unexpected error while loading RAG pipeline")
        yield
        app.state.pipeline = None

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=API_DESCRIPTION,
        openapi_tags=TAGS_META,
        lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.settings = settings
    app.state.metrics = metrics
    app.state.cache = cache
    app.state.pipeline = pipeline
    app.state.pipeline_error = None
    app.state.started_at = time.time()

    # ------------------------------------------------------------------
    # Middleware: correlation id, access timing, request counters.
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def request_context_middleware(  # type: ignore[name-defined]
        request: Request, call_next: Any
    ) -> Response:
        """Attach ``X-Request-ID``, record latency and count failures."""
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            metrics.inc("requests_total")
            metrics.inc("requests_failed")
            raise
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        metrics.inc("requests_total")
        if response.status_code >= 400:
            metrics.inc("requests_failed")
        metrics.observe("request", elapsed_ms)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    # ------------------------------------------------------------------
    # Exception handlers: stable error envelope for every failure path.
    # ------------------------------------------------------------------
    def _request_id(request: Request) -> str | None:
        return getattr(request.state, "request_id", None)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Turn Pydantic failures into the standard 422 envelope."""
        # Literal 422: Starlette deprecated HTTP_422_UNPROCESSABLE_ENTITY in
        # favour of HTTP_422_UNPROCESSABLE_CONTENT, which older releases lack.
        return JSONResponse(
            status_code=422,
            content=jsonable_encoder(
                {
                    "error": "validation_error",
                    "message": "Request validation failed.",
                    "detail": exc.errors(),
                    "request_id": _request_id(request),
                },
            ),
        )

    @app.exception_handler(RAGAPIError)
    async def _handle_rag_error(request: Request, exc: RAGAPIError) -> JSONResponse:
        """Map domain errors onto their declared HTTP status codes."""
        return JSONResponse(
            status_code=exc.status_code,
            content=jsonable_encoder(
                {
                    "error": exc.code,
                    "message": exc.message,
                    "detail": exc.detail,
                    "request_id": _request_id(request),
                },
            ),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        """Log unexpected failures and return a sanitized 500."""
        logger.error(
            "Unhandled error request_id=%s path=%s",
            _request_id(request),
            request.url.path,
            exc_info=exc,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_error",
                "message": "An unexpected error occurred.",
                "detail": None,
                "request_id": _request_id(request),
            },
        )

    # ------------------------------------------------------------------
    # Routes.
    # ------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, Any]:
        """Service discovery: name, version and docs link."""
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs" if settings.docs_enabled else None,
            "health": "/health",
            "metrics": "/metrics",
        }

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["ops"],
        summary="Service health probe",
        responses={
            200: {"description": "Pipeline ready."},
            503: {"model": HealthResponse, "description": "Pipeline degraded."},
        },
    )
    async def health(request: Request) -> Response:
        """Report pipeline readiness, cache status and uptime.

        Returns HTTP 200 when the pipeline is loaded, 503 otherwise so load
        balancers and orchestrators can act on the probe.
        """
        state = request.app.state
        pipeline_instance: RAGPipeline | None = getattr(state, "pipeline", None)
        ready = pipeline_instance is not None
        cache_state: TTLCache[dict[str, Any]] | None = getattr(state, "cache", None)
        cache_stats = cache_state.stats() if cache_state is not None else None
        body = HealthResponse(
            status="ok" if ready else "degraded",
            version=APP_VERSION,
            uptime_seconds=round(time.time() - state.started_at, 3),
            pipeline=PipelineHealth(
                ready=ready,
                name=type(pipeline_instance).__name__ if ready else None,
                error=getattr(state, "pipeline_error", None),
                info=_pipeline_info(pipeline_instance),
            ),
            cache=CacheHealth(
                enabled=cache_state is not None,
                size=int(cache_stats["size"]) if cache_stats else 0,
                hits=int(cache_stats["hits"]) if cache_stats else 0,
                misses=int(cache_stats["misses"]) if cache_stats else 0,
                ttl_seconds=settings.cache_ttl_seconds,
            ),
            docs_url="/docs" if settings.docs_enabled else None,
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK if ready else 503,
            content=body.model_dump(),
        )

    @app.post(
        "/query",
        response_model=QueryResponse,
        tags=["rag"],
        summary="Answer a question with retrieved sources",
        responses=_ERROR_RESPONSES,
    )
    async def query(payload: QueryRequest, request: Request) -> QueryResponse:
        """Run the RAG pipeline for ``payload.question``.

        Applies settings-driven bounds, consults the response cache, executes
        the pipeline, records metrics and returns the structured answer.
        """
        request_id = getattr(request.state, "request_id", None)
        metrics.inc("query_total")
        start = time.perf_counter()
        try:
            pipeline_instance = getattr(request.app.state, "pipeline", None)
            if pipeline_instance is None:
                raise PipelineUnavailableError(
                    getattr(request.app.state, "pipeline_error", None)
                    or "RAG pipeline is not initialized.",
                )

            from .dependencies import (  # local import avoids circulars
                build_cache_key,
                validate_query_request,
            )

            question, top_k = validate_query_request(payload, settings)
            cache_key = build_cache_key(question, top_k, payload.include_sources)

            cached_payload: dict[str, Any] | None = None
            if cache is not None:
                cached_payload = cache.get(cache_key)
                if cached_payload is not None:
                    metrics.inc("query_cached")
                    metrics.inc("cache_hits")
                    return QueryResponse(
                        **cached_payload,
                        cached=True,
                        request_id=request_id,
                    )
                metrics.inc("cache_misses")

            raw_result = pipeline_instance.query(question, top_k)
            pipeline_ms = (time.perf_counter() - start) * 1000.0
            metrics.observe("pipeline", pipeline_ms)

            result = _normalize_result(raw_result, top_k)
            sources = result.sources if payload.include_sources else []
            payload_dict: dict[str, Any] = {
                "answer": result.answer,
                "question": question,
                "sources": [source.model_dump() for source in sources],
                "top_k": top_k,
                "latency_ms": round(pipeline_ms, 2),
            }
            if cache is not None:
                cache.set(cache_key, payload_dict)
            return QueryResponse(
                **payload_dict,
                cached=False,
                request_id=request_id,
            )
        except RAGAPIError:
            raise
        except Exception:  # noqa: BLE001 - surface as structured 502
            metrics.observe("pipeline", (time.perf_counter() - start) * 1000.0)
            logger.exception("Pipeline query failed request_id=%s", request_id)
            raise PipelineExecutionError(
                "The RAG pipeline failed while answering.",
                # full exception stays server-side (logged above); clients get
                # a fixed, non-sensitive detail only
            ) from None

    @app.get(
        "/metrics",
        tags=["ops"],
        summary="Service metrics (JSON or Prometheus)",
        response_model=MetricsResponse,
        responses={
            200: {
                "content": {
                    "text/plain": {
                        "example": (
                            "# TYPE rag_api_requests_total counter\n"
                            "rag_api_requests_total 1\n"
                        ),
                    },
                    "application/json": {},
                },
                "description": "Metrics payload.",
            },
        },
    )
    async def metrics_endpoint(
        request: Request,
        format: str = Query(  # noqa: A002 - matches Prometheus convention
            "json",
            pattern="^(json|prometheus)$",
            description="Output format: `json` (default) or `prometheus`.",
        ),
    ) -> Response:
        """Expose request counters, cache statistics and latency percentiles."""
        state = request.app.state
        cache_state: TTLCache[dict[str, Any]] | None = getattr(state, "cache", None)
        cache_stats = (
            cache_state.stats()
            if cache_state is not None
            else {
                "size": 0,
                "hits": 0,
                "misses": 0,
                "hit_rate": 0.0,
            }
        )
        pipeline_instance: RAGPipeline | None = getattr(state, "pipeline", None)
        counters = metrics.snapshot()["counters"]
        request_latency = metrics.latency_stats("request")
        pipeline_latency = metrics.latency_stats("pipeline")

        extra_gauges: dict[str, float] = {
            "cache_size": float(cache_stats["size"]),
            "cache_hit_rate": float(cache_stats["hit_rate"]),
            "pipeline_ready": 1.0 if pipeline_instance is not None else 0.0,
        }
        if format == "prometheus":
            return Response(
                content=metrics.to_prometheus(extra_gauges),
                media_type="text/plain; version=0.0.4; charset=utf-8",
            )

        body = MetricsResponse(
            uptime_seconds=float(metrics.snapshot()["uptime_seconds"]),
            requests_total=int(counters.get("requests_total", 0)),
            requests_failed=int(counters.get("requests_failed", 0)),
            query_total=int(counters.get("query_total", 0)),
            query_cached=int(counters.get("query_cached", 0)),
            cache_hits=int(cache_stats["hits"]),
            cache_misses=int(cache_stats["misses"]),
            cache_hit_rate=float(cache_stats["hit_rate"]),
            cache_size=int(cache_stats["size"]),
            request_latency_ms=LatencyStats(**request_latency),
            pipeline_latency_ms=LatencyStats(**pipeline_latency),
            pipeline=(
                {
                    "ready": pipeline_instance is not None,
                    "name": type(pipeline_instance).__name__
                    if pipeline_instance is not None
                    else None,
                    "queries_served": getattr(pipeline_instance, "query_count", None),
                }
                if pipeline_instance is not None
                else None
            ),
        )
        return JSONResponse(content=body.model_dump())

    return app


#: Module-level ASGI app for ``uvicorn api.main:app``.
app = create_app()

__all__ = ["app", "create_app"]
