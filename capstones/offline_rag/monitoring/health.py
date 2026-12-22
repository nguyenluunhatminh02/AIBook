"""
Health check module for the RAG assistant.

Provides comprehensive health checking for all system components
including model availability, index status, and resource usage.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

from monitoring.config import MonitoringConfig
from monitoring.logging import get_logger
from monitoring.metrics import get_metrics

logger = get_logger(__name__)


class HealthStatus(str, Enum):
    """Health status enumeration."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass
class HealthCheckResult:
    """Result of a single health check.

    Attributes:
        name: Name of the component being checked.
        status: Health status.
        message: Human-readable status message.
        latency_ms: Time taken for the check in milliseconds.
        details: Additional details about the check.
    """

    name: str
    status: HealthStatus
    message: str
    latency_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of the health check result.
        """
        return {
            "name": self.name,
            "status": self.status.value,
            "message": self.message,
            "latency_ms": round(self.latency_ms, 2),
            "details": self.details,
        }


@dataclass
class OverallHealth:
    """Overall system health status.

    Attributes:
        status: Aggregated health status.
        checks: List of individual health check results.
        timestamp: Unix timestamp of the health check.
        uptime_seconds: System uptime in seconds.
    """

    status: HealthStatus
    checks: list[HealthCheckResult]
    timestamp: float
    uptime_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of the overall health.
        """
        return {
            "status": self.status.value,
            "timestamp": self.timestamp,
            "uptime_seconds": round(self.uptime_seconds, 2),
            "checks": [check.to_dict() for check in self.checks],
            "summary": {
                "total": len(self.checks),
                "healthy": sum(
                    1 for c in self.checks if c.status == HealthStatus.HEALTHY
                ),
                "degraded": sum(
                    1 for c in self.checks if c.status == HealthStatus.DEGRADED
                ),
                "unhealthy": sum(
                    1 for c in self.checks if c.status == HealthStatus.UNHEALTHY
                ),
            },
        }


class HealthChecker:
    """Comprehensive health checker for the RAG system.

    Runs periodic health checks on all system components and
    aggregates results into an overall health status.
    """

    def __init__(
        self,
        config: Optional[MonitoringConfig] = None,
        data_dir: str = "./data",
        models_dir: str = "./models",
    ) -> None:
        """Initialize the health checker.

        Args:
            config: Monitoring configuration. If None, loads from environment.
            data_dir: Path to the data directory.
            models_dir: Path to the models directory.
        """
        self.config = config or MonitoringConfig.from_env()
        self.data_dir = data_dir
        self.models_dir = models_dir
        self._start_time = time.time()
        self._checks: list[Callable[[], HealthCheckResult]] = []
        self._last_result: Optional[OverallHealth] = None
        self._metrics = get_metrics()

        # Register default checks
        self.register_check(self._check_disk_space)
        self.register_check(self._check_data_directory)
        self.register_check(self._check_models_directory)
        self.register_check(self._check_memory_usage)

    def register_check(
        self, check_fn: Callable[[], HealthCheckResult]
    ) -> None:
        """Register a health check function.

        Args:
            check_fn: Function that returns a HealthCheckResult.
        """
        self._checks.append(check_fn)

    def _check_disk_space(self) -> HealthCheckResult:
        """Check available disk space.

        Returns:
            HealthCheckResult with disk space status.
        """
        start = time.perf_counter()
        try:
            total, used, free = shutil.disk_usage("/")
            free_gb = free / (1024**3)
            used_percent = (used / total) * 100

            if free_gb < 1.0:
                status = HealthStatus.UNHEALTHY
                message = f"Critical: Only {free_gb:.2f} GB free"
            elif free_gb < 5.0:
                status = HealthStatus.DEGRADED
                message = f"Low disk space: {free_gb:.2f} GB free"
            else:
                status = HealthStatus.HEALTHY
                message = f"Disk space OK: {free_gb:.2f} GB free"

            latency_ms = (time.perf_counter() - start) * 1000
            return HealthCheckResult(
                name="disk_space",
                status=status,
                message=message,
                latency_ms=latency_ms,
                details={
                    "free_gb": round(free_gb, 2),
                    "used_percent": round(used_percent, 2),
                    "total_gb": round(total / (1024**3), 2),
                },
            )
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return HealthCheckResult(
                name="disk_space",
                status=HealthStatus.UNHEALTHY,
                message=f"Failed to check disk space: {e}",
                latency_ms=latency_ms,
            )

    def _check_data_directory(self) -> HealthCheckResult:
        """Check data directory accessibility and contents.

        Returns:
            HealthCheckResult with data directory status.
        """
        start = time.perf_counter()
        try:
            if not os.path.exists(self.data_dir):
                latency_ms = (time.perf_counter() - start) * 1000
                return HealthCheckResult(
                    name="data_directory",
                    status=HealthStatus.UNHEALTHY,
                    message=f"Data directory not found: {self.data_dir}",
                    latency_ms=latency_ms,
                )

            if not os.access(self.data_dir, os.R_OK | os.W_OK):
                latency_ms = (time.perf_counter() - start) * 1000
                return HealthCheckResult(
                    name="data_directory",
                    status=HealthStatus.UNHEALTHY,
                    message=f"Data directory not accessible: {self.data_dir}",
                    latency_ms=latency_ms,
                )

            # Check for expected files
            expected_files = ["corpus_manifest.txt", "chunks.jsonl"]
            missing = []
            for f in expected_files:
                path = os.path.join(self.data_dir, f)
                if not os.path.exists(path):
                    missing.append(f)

            latency_ms = (time.perf_counter() - start) * 1000
            if missing:
                return HealthCheckResult(
                    name="data_directory",
                    status=HealthStatus.DEGRADED,
                    message=f"Missing expected files: {', '.join(missing)}",
                    latency_ms=latency_ms,
                    details={"missing_files": missing},
                )
            else:
                return HealthCheckResult(
                    name="data_directory",
                    status=HealthStatus.HEALTHY,
                    message="Data directory OK",
                    latency_ms=latency_ms,
                    details={"path": self.data_dir},
                )
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return HealthCheckResult(
                name="data_directory",
                status=HealthStatus.UNHEALTHY,
                message=f"Error checking data directory: {e}",
                latency_ms=latency_ms,
            )

    def _check_models_directory(self) -> HealthCheckResult:
        """Check models directory and model availability.

        Returns:
            HealthCheckResult with models directory status.
        """
        start = time.perf_counter()
        try:
            if not os.path.exists(self.models_dir):
                latency_ms = (time.perf_counter() - start) * 1000
                return HealthCheckResult(
                    name="models_directory",
                    status=HealthStatus.UNHEALTHY,
                    message=f"Models directory not found: {self.models_dir}",
                    latency_ms=latency_ms,
                )

            # Check for expected model files
            expected_models = [
                "multilingual-e5-small",
                "bge-reranker-v2-m3",
            ]
            found_models = []
            missing_models = []

            for model_name in expected_models:
                model_path = os.path.join(self.models_dir, model_name)
                if os.path.exists(model_path):
                    found_models.append(model_name)
                else:
                    missing_models.append(model_name)

            latency_ms = (time.perf_counter() - start) * 1000
            if missing_models:
                status = (
                    HealthStatus.DEGRADED
                    if found_models
                    else HealthStatus.UNHEALTHY
                )
                return HealthCheckResult(
                    name="models_directory",
                    status=status,
                    message=f"Missing models: {', '.join(missing_models)}",
                    latency_ms=latency_ms,
                    details={
                        "found": found_models,
                        "missing": missing_models,
                    },
                )
            else:
                return HealthCheckResult(
                    name="models_directory",
                    status=HealthStatus.HEALTHY,
                    message="All models available",
                    latency_ms=latency_ms,
                    details={"models": found_models},
                )
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return HealthCheckResult(
                name="models_directory",
                status=HealthStatus.UNHEALTHY,
                message=f"Error checking models: {e}",
                latency_ms=latency_ms,
            )

    def _check_memory_usage(self) -> HealthCheckResult:
        """Check system memory usage.

        Returns:
            HealthCheckResult with memory usage status.
        """
        start = time.perf_counter()
        try:
            # Read from /proc/meminfo on Linux
            if os.path.exists("/proc/meminfo"):
                with open("/proc/meminfo", "r") as f:
                    meminfo = {}
                    for line in f:
                        parts = line.split(":")
                        if len(parts) == 2:
                            key = parts[0].strip()
                            value = parts[1].strip().split()[0]
                            meminfo[key] = int(value)

                total_kb = meminfo.get("MemTotal", 0)
                available_kb = meminfo.get("MemAvailable", 0)
                used_kb = total_kb - available_kb
                used_percent = (used_kb / total_kb * 100) if total_kb > 0 else 0

                available_gb = available_kb / (1024**2)

                if used_percent > 95:
                    status = HealthStatus.UNHEALTHY
                    message = f"Critical: {used_percent:.1f}% memory used"
                elif used_percent > 85:
                    status = HealthStatus.DEGRADED
                    message = f"High memory usage: {used_percent:.1f}%"
                else:
                    status = HealthStatus.HEALTHY
                    message = f"Memory OK: {used_percent:.1f}% used"

                latency_ms = (time.perf_counter() - start) * 1000
                return HealthCheckResult(
                    name="memory_usage",
                    status=status,
                    message=message,
                    latency_ms=latency_ms,
                    details={
                        "used_percent": round(used_percent, 2),
                        "available_gb": round(available_gb, 2),
                        "total_gb": round(total_kb / (1024**2), 2),
                    },
                )
            else:
                latency_ms = (time.perf_counter() - start) * 1000
                return HealthCheckResult(
                    name="memory_usage",
                    status=HealthStatus.HEALTHY,
                    message="Memory check not available on this platform",
                    latency_ms=latency_ms,
                )
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return HealthCheckResult(
                name="memory_usage",
                status=HealthStatus.DEGRADED,
                message=f"Failed to check memory: {e}",
                latency_ms=latency_ms,
            )

    def check(self) -> OverallHealth:
        """Run all health checks and return overall status.

        Returns:
            OverallHealth with aggregated results.
        """
        checks = []
        for check_fn in self._checks:
            try:
                result = check_fn()
                checks.append(result)
            except Exception as e:
                logger.error("Health check failed: %s", e, exc_info=True)
                checks.append(
                    HealthCheckResult(
                        name=getattr(check_fn, "__name__", "unknown"),
                        status=HealthStatus.UNHEALTHY,
                        message=f"Check failed with exception: {e}",
                        latency_ms=0.0,
                    )
                )

        # Determine overall status
        if any(c.status == HealthStatus.UNHEALTHY for c in checks):
            overall_status = HealthStatus.UNHEALTHY
        elif any(c.status == HealthStatus.DEGRADED for c in checks):
            overall_status = HealthStatus.DEGRADED
        else:
            overall_status = HealthStatus.HEALTHY

        uptime = time.time() - self._start_time
        result = OverallHealth(
            status=overall_status,
            checks=checks,
            timestamp=time.time(),
            uptime_seconds=uptime,
        )

        self._last_result = result

        # Record availability check
        self._metrics.record_availability_check(
            overall_status == HealthStatus.HEALTHY
        )

        return result

    async def check_async(self) -> OverallHealth:
        """Run health checks asynchronously.

        Returns:
            OverallHealth with aggregated results.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.check)

    def get_last_result(self) -> Optional[OverallHealth]:
        """Get the last health check result.

        Returns:
            Last OverallHealth result, or None if no check has been run.
        """
        return self._last_result

    def is_healthy(self) -> bool:
        """Quick check if the system is healthy.

        Returns:
            True if the last check reported healthy status.
        """
        if self._last_result is None:
            self.check()
        return (
            self._last_result is not None
            and self._last_result.status == HealthStatus.HEALTHY
        )