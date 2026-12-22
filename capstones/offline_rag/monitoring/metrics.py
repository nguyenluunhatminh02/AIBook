"""
Prometheus metrics definitions for the RAG assistant.

Defines all metrics used for monitoring query latency, cache performance,
retrieval quality, and system health.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from monitoring.config import MonitoringConfig
from monitoring.logging import get_logger

logger = get_logger(__name__)

# Try to import prometheus_client; provide stubs if unavailable
try:
    from prometheus_client import (
        Counter,
        Gauge,
        Histogram,
        Summary,
        generate_latest,
        CONTENT_TYPE_LATEST,
    )

    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    logger.warning(
        "prometheus_client not installed. Metrics collection disabled. "
        "Install with: pip install prometheus-client"
    )


@dataclass
class MetricsRegistry:
    """Registry for all Prometheus metrics.

    Centralizes metric definitions and provides convenient access methods.
    All metrics are registered with the default Prometheus registry.

    Attributes:
        config: Monitoring configuration.
        _initialized: Whether metrics have been registered.
    """

    config: MonitoringConfig = field(default_factory=MonitoringConfig.from_env)
    _initialized: bool = field(default=False, init=False)

    # Query latency metrics
    query_latency_seconds: object = field(default=None, init=False)
    search_latency_seconds: object = field(default=None, init=False)
    ask_latency_seconds: object = field(default=None, init=False)
    ingest_latency_seconds: object = field(default=None, init=False)

    # Cache metrics
    cache_hits_total: object = field(default=None, init=False)
    cache_misses_total: object = field(default=None, init=False)
    cache_hit_ratio: object = field(default=None, init=False)

    # Retrieval quality metrics
    retrieval_score: object = field(default=None, init=False)
    retrieval_result_count: object = field(default=None, init=False)
    rerank_score: object = field(default=None, init=False)

    # System metrics
    active_queries: object = field(default=None, init=False)
    total_queries: object = field(default=None, init=False)
    total_errors: object = field(default=None, init=False)
    chunk_count: object = field(default=None, init=False)

    # SLO tracking
    slo_latency_breaches: object = field(default=None, init=False)
    slo_availability_checks: object = field(default=None, init=False)
    slo_availability_failures: object = field(default=None, init=False)

    def initialize(self) -> None:
        """Register all metrics with Prometheus.

        This method is idempotent - calling it multiple times has no effect.
        """
        if self._initialized or not PROMETHEUS_AVAILABLE or not self.config.metrics_enabled:
            return

        labels = ["endpoint", "method"]

        # Query latency histograms
        self.query_latency_seconds = Histogram(
            "rag_query_latency_seconds",
            "Time spent processing queries",
            labelnames=labels,
            buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
        )

        self.search_latency_seconds = Histogram(
            "rag_search_latency_seconds",
            "Time spent on retrieval-only search",
            labelnames=["profile"],  # gpu or cpu
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
        )

        self.ask_latency_seconds = Histogram(
            "rag_ask_latency_seconds",
            "Time spent on full ask pipeline (search + rerank + generation)",
            labelnames=["profile"],  # gpu or cpu
            buckets=(0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0),
        )

        self.ingest_latency_seconds = Histogram(
            "rag_ingest_latency_seconds",
            "Time spent ingesting documents",
            buckets=(1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0),
        )

        # Cache metrics
        self.cache_hits_total = Counter(
            "rag_cache_hits_total",
            "Total number of cache hits",
            labelnames=["cache_type"],  # query, retrieval, embedding
        )

        self.cache_misses_total = Counter(
            "rag_cache_misses_total",
            "Total number of cache misses",
            labelnames=["cache_type"],
        )

        self.cache_hit_ratio = Gauge(
            "rag_cache_hit_ratio",
            "Current cache hit ratio",
            labelnames=["cache_type"],
        )

        # Retrieval quality metrics
        self.retrieval_score = Histogram(
            "rag_retrieval_score",
            "Distribution of retrieval similarity scores",
            buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        )

        self.retrieval_result_count = Histogram(
            "rag_retrieval_result_count",
            "Number of results returned per query",
            buckets=(0, 1, 2, 3, 5, 10, 20, 50),
        )

        self.rerank_score = Histogram(
            "rag_rerank_score",
            "Distribution of reranker scores",
            buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        )

        # System metrics
        self.active_queries = Gauge(
            "rag_active_queries",
            "Number of queries currently being processed",
        )

        self.total_queries = Counter(
            "rag_total_queries_total",
            "Total number of queries processed",
            labelnames=["endpoint", "status"],  # status: success, error, timeout
        )

        self.total_errors = Counter(
            "rag_total_errors_total",
            "Total number of errors",
            labelnames=["error_type", "endpoint"],
        )

        self.chunk_count = Gauge(
            "rag_chunk_count",
            "Number of chunks in the index",
            labelnames=["source"],
        )

        # SLO tracking
        self.slo_latency_breaches = Counter(
            "rag_slo_latency_breaches_total",
            "Number of SLO latency breaches",
            labelnames=["endpoint"],
        )

        self.slo_availability_checks = Counter(
            "rag_slo_availability_checks_total",
            "Total number of availability checks",
        )

        self.slo_availability_failures = Counter(
            "rag_slo_availability_failures_total",
            "Total number of availability check failures",
        )

        self._initialized = True
        logger.info("Prometheus metrics initialized successfully")

    def record_query_latency(
        self,
        duration: float,
        endpoint: str = "query",
        method: str = "POST",
    ) -> None:
        """Record query latency.

        Args:
            duration: Latency in seconds.
            endpoint: API endpoint name.
            method: HTTP method.
        """
        if self.query_latency_seconds and PROMETHEUS_AVAILABLE:
            self.query_latency_seconds.labels(endpoint=endpoint, method=method).observe(
                duration
            )

    def record_search_latency(
        self, duration: float, profile: str = "cpu"
    ) -> None:
        """Record search-only latency.

        Args:
            duration: Latency in seconds.
            profile: Hardware profile ('gpu' or 'cpu').
        """
        if self.search_latency_seconds and PROMETHEUS_AVAILABLE:
            self.search_latency_seconds.labels(profile=profile).observe(duration)

    def record_ask_latency(
        self, duration: float, profile: str = "cpu"
    ) -> None:
        """Record full ask pipeline latency.

        Args:
            duration: Latency in seconds.
            profile: Hardware profile ('gpu' or 'cpu').
        """
        if self.ask_latency_seconds and PROMETHEUS_AVAILABLE:
            self.ask_latency_seconds.labels(profile=profile).observe(duration)

    def record_cache_hit(self, cache_type: str = "query") -> None:
        """Record a cache hit.

        Args:
            cache_type: Type of cache (query, retrieval, embedding).
        """
        if self.cache_hits_total and PROMETHEUS_AVAILABLE:
            self.cache_hits_total.labels(cache_type=cache_type).inc()
            self._update_cache_ratio(cache_type)

    def record_cache_miss(self, cache_type: str = "query") -> None:
        """Record a cache miss.

        Args:
            cache_type: Type of cache (query, retrieval, embedding).
        """
        if self.cache_misses_total and PROMETHEUS_AVAILABLE:
            self.cache_misses_total.labels(cache_type=cache_type).inc()
            self._update_cache_ratio(cache_type)

    def _update_cache_ratio(self, cache_type: str) -> None:
        """Update cache hit ratio gauge.

        Args:
            cache_type: Type of cache to update ratio for.
        """
        if not (
            self.cache_hit_ratio
            and self.cache_hits_total
            and self.cache_misses_total
            and PROMETHEUS_AVAILABLE
        ):
            return

        try:
            hits = self.cache_hits_total.labels(cache_type=cache_type)._value.get()
            misses = self.cache_misses_total.labels(cache_type=cache_type)._value.get()
            total = hits + misses
            if total > 0:
                ratio = hits / total
                self.cache_hit_ratio.labels(cache_type=cache_type).set(ratio)
        except Exception as e:
            logger.debug("Failed to update cache ratio: %s", e)

    def record_retrieval_score(self, score: float) -> None:
        """Record a retrieval similarity score.

        Args:
            score: Similarity score (typically 0.0 to 1.0).
        """
        if self.retrieval_score and PROMETHEUS_AVAILABLE:
            self.retrieval_score.observe(score)

    def record_retrieval_result_count(self, count: int) -> None:
        """Record the number of retrieval results.

        Args:
            count: Number of results returned.
        """
        if self.retrieval_result_count and PROMETHEUS_AVAILABLE:
            self.retrieval_result_count.observe(count)

    def record_rerank_score(self, score: float) -> None:
        """Record a reranker score.

        Args:
            score: Reranker score (typically 0.0 to 1.0).
        """
        if self.rerank_score and PROMETHEUS_AVAILABLE:
            self.rerank_score.observe(score)

    def set_active_queries(self, count: int) -> None:
        """Set the number of active queries.

        Args:
            count: Current number of active queries.
        """
        if self.active_queries and PROMETHEUS_AVAILABLE:
            self.active_queries.set(count)

    def record_query(
        self, endpoint: str = "query", status: str = "success"
    ) -> None:
        """Record a completed query.

        Args:
            endpoint: API endpoint name.
            status: Query status (success, error, timeout).
        """
        if self.total_queries and PROMETHEUS_AVAILABLE:
            self.total_queries.labels(endpoint=endpoint, status=status).inc()

    def record_error(
        self, error_type: str, endpoint: str = "query"
    ) -> None:
        """Record an error.

        Args:
            error_type: Type of error (e.g., 'timeout', 'model_load', 'index_error').
            endpoint: API endpoint where error occurred.
        """
        if self.total_errors and PROMETHEUS_AVAILABLE:
            self.total_errors.labels(error_type=error_type, endpoint=endpoint).inc()

    def set_chunk_count(self, count: int, source: str = "all") -> None:
        """Set the number of chunks in the index.

        Args:
            count: Number of chunks.
            source: Source label for the chunks.
        """
        if self.chunk_count and PROMETHEUS_AVAILABLE:
            self.chunk_count.labels(source=source).set(count)

    def record_slo_latency_breach(self, endpoint: str) -> None:
        """Record an SLO latency breach.

        Args:
            endpoint: Endpoint that breached the SLO.
        """
        if self.slo_latency_breaches and PROMETHEUS_AVAILABLE:
            self.slo_latency_breaches.labels(endpoint=endpoint).inc()

    def record_availability_check(self, success: bool) -> None:
        """Record an availability check.

        Args:
            success: Whether the check passed.
        """
        if self.slo_availability_checks and PROMETHEUS_AVAILABLE:
            self.slo_availability_checks.inc()
            if not success and self.slo_availability_failures:
                self.slo_availability_failures.inc()

    def get_metrics_output(self) -> bytes:
        """Get the current metrics in Prometheus text format.

        Returns:
            Bytes containing the metrics in Prometheus exposition format.
        """
        if not PROMETHEUS_AVAILABLE:
            return b"# Prometheus client not available\n"
        return generate_latest()

    def get_metrics_content_type(self) -> str:
        """Get the content type for metrics output.

        Returns:
            Content type string for Prometheus metrics.
        """
        if not PROMETHEUS_AVAILABLE:
            return "text/plain"
        return CONTENT_TYPE_LATEST


# Global metrics instance
_metrics: Optional[MetricsRegistry] = None


def get_metrics() -> MetricsRegistry:
    """Get the global metrics registry instance.

    Creates and initializes the registry on first call.

    Returns:
        The global MetricsRegistry instance.
    """
    global _metrics
    if _metrics is None:
        _metrics = MetricsRegistry()
        _metrics.initialize()
    return _metrics