"""
FastAPI middleware for automatic metrics collection.

Provides middleware that automatically tracks request latency,
error rates, and other metrics for all API endpoints.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

from monitoring.config import MonitoringConfig
from monitoring.logging import get_logger
from monitoring.metrics import get_metrics
from monitoring.slo import SLOTracker

logger = get_logger(__name__)

# Try to import Starlette/FastAPI; provide stubs if unavailable
try:
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import Response

    STARLETTE_AVAILABLE = True
except ImportError:
    STARLETTE_AVAILABLE = False
    logger.debug(
        "starlette not installed. MetricsMiddleware will be a no-op. "
        "Install with: pip install starlette"
    )
    # Stub classes for type hints
    class BaseHTTPMiddleware:  # type: ignore[no-redef]
        pass

    class Request:  # type: ignore[no-redef]
        pass

    class Response:  # type: ignore[no-redef]
        pass


if STARLETTE_AVAILABLE:

    class MetricsMiddleware(BaseHTTPMiddleware):
        """FastAPI middleware for automatic metrics collection.

        Tracks request latency, error rates, and SLO compliance
        for all HTTP requests passing through the application.
        """

        def __init__(
            self,
            app: Callable,
            config: Optional[MonitoringConfig] = None,
            slo_tracker: Optional[SLOTracker] = None,
            hardware_profile: str = "cpu",
        ) -> None:
            """Initialize the metrics middleware.

            Args:
                app: The FastAPI/Starlette application.
                config: Monitoring configuration. If None, loads from environment.
                slo_tracker: SLO tracker instance. If None, creates a new one.
                hardware_profile: Hardware profile ('gpu' or 'cpu') for latency SLOs.
            """
            super().__init__(app)
            self.config = config or MonitoringConfig.from_env()
            self.metrics = get_metrics()
            self.slo_tracker = slo_tracker or SLOTracker(self.config)
            self.hardware_profile = hardware_profile
            self._active_requests = 0

        async def dispatch(
            self, request: Request, call_next: Callable
        ) -> Response:
            """Process the request and collect metrics.

            Args:
                request: The incoming HTTP request.
                call_next: The next middleware or route handler.

            Returns:
                The HTTP response.
            """
            start_time = time.perf_counter()
            endpoint = request.url.path
            method = request.method

            # Track active requests
            self._active_requests += 1
            self.metrics.set_active_queries(self._active_requests)

            try:
                response = await call_next(request)
                duration = time.perf_counter() - start_time
                status_code = response.status_code

                # Determine status category
                if 200 <= status_code < 400:
                    status = "success"
                elif 400 <= status_code < 500:
                    status = "client_error"
                else:
                    status = "server_error"

                # Record metrics
                self.metrics.record_query_latency(
                    duration=duration, endpoint=endpoint, method=method
                )
                self.metrics.record_query(endpoint=endpoint, status=status)

                # Record endpoint-specific latency for SLO tracking
                if endpoint == "/search":
                    self.metrics.record_search_latency(
                        duration=duration, profile=self.hardware_profile
                    )
                    self.slo_tracker.record_latency(
                        slo_name="search_latency_p95",
                        latency_seconds=duration,
                        endpoint=endpoint,
                    )
                elif endpoint == "/ask":
                    self.metrics.record_ask_latency(
                        duration=duration, profile=self.hardware_profile
                    )
                    slo_name = (
                        "ask_latency_p95_gpu"
                        if self.hardware_profile == "gpu"
                        else "ask_latency_p95_cpu"
                    )
                    self.slo_tracker.record_latency(
                        slo_name=slo_name,
                        latency_seconds=duration,
                        endpoint=endpoint,
                    )
                elif endpoint == "/health":
                    self.slo_tracker.record_latency(
                        slo_name="health_check_latency",
                        latency_seconds=duration,
                        endpoint=endpoint,
                    )

                # Log slow requests
                if duration > self.config.slo_p95_latency_seconds:
                    logger.warning(
                        "Slow request: %s %s took %.3fs (SLO: %.3fs)",
                        method,
                        endpoint,
                        duration,
                        self.config.slo_p95_latency_seconds,
                    )

                return response

            except Exception as e:
                duration = time.perf_counter() - start_time
                error_type = type(e).__name__

                # Record error metrics
                self.metrics.record_query(endpoint=endpoint, status="error")
                self.metrics.record_error(error_type=error_type, endpoint=endpoint)
                self.metrics.record_query_latency(
                    duration=duration, endpoint=endpoint, method=method
                )

                logger.error(
                    "Request failed: %s %s - %s (%.3fs)",
                    method,
                    endpoint,
                    error_type,
                    duration,
                    exc_info=True,
                )

                raise
            finally:
                self._active_requests -= 1
                self.metrics.set_active_queries(self._active_requests)

else:
    # Stub when Starlette is not available
    class MetricsMiddleware:  # type: ignore[no-redef]
        """Stub middleware when Starlette is not available."""

        def __init__(self, *args, **kwargs) -> None:
            """Initialize stub middleware."""
            logger.warning(
                "MetricsMiddleware is a no-op because starlette is not installed"
            )

        async def dispatch(self, request: object, call_next: Callable) -> object:
            """Pass through to the next handler."""
            return await call_next(request)