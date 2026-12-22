"""Tests for health checks."""

import os
import tempfile
import pytest
from monitoring.health import HealthChecker, HealthStatus, HealthCheckResult


class TestHealthChecker:
    """Test suite for HealthChecker."""

    def test_initialization(self):
        """Test that health checker initializes correctly."""
        checker = HealthChecker()
        assert checker.config is not None
        assert len(checker._checks) > 0

    def test_disk_space_check(self):
        """Test disk space health check."""
        checker = HealthChecker()
        result = checker._check_disk_space()

        assert isinstance(result, HealthCheckResult)
        assert result.name == "disk_space"
        assert result.status in [
            HealthStatus.HEALTHY,
            HealthStatus.DEGRADED,
            HealthStatus.UNHEALTHY,
        ]
        assert "free_gb" in result.details

    def test_data_directory_check_missing(self):
        """Test data directory check when directory is missing."""
        checker = HealthChecker(data_dir="/nonexistent/path")
        result = checker._check_data_directory()

        assert result.status == HealthStatus.UNHEALTHY
        assert "not found" in result.message

    def test_data_directory_check_exists(self):
        """Test data directory check when directory exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            checker = HealthChecker(data_dir=tmpdir)
            result = checker._check_data_directory()

            # Should be degraded because expected files are missing
            assert result.status in [
                HealthStatus.HEALTHY,
                HealthStatus.DEGRADED,
            ]

    def test_models_directory_check_missing(self):
        """Test models directory check when directory is missing."""
        checker = HealthChecker(models_dir="/nonexistent/models")
        result = checker._check_models_directory()

        assert result.status == HealthStatus.UNHEALTHY

    def test_memory_check(self):
        """Test memory usage check."""
        checker = HealthChecker()
        result = checker._check_memory_usage()

        assert isinstance(result, HealthCheckResult)
        assert result.name == "memory_usage"
        # On Linux, should have memory details
        if os.path.exists("/proc/meminfo"):
            assert "used_percent" in result.details

    def test_overall_health_check(self):
        """Test running all health checks."""
        checker = HealthChecker()
        result = checker.check()

        assert result.status in [
            HealthStatus.HEALTHY,
            HealthStatus.DEGRADED,
            HealthStatus.UNHEALTHY,
        ]
        assert len(result.checks) > 0
        assert result.timestamp > 0
        assert result.uptime_seconds >= 0

    def test_health_to_dict(self):
        """Test converting health result to dictionary."""
        checker = HealthChecker()
        result = checker.check()
        result_dict = result.to_dict()

        assert "status" in result_dict
        assert "checks" in result_dict
        assert "summary" in result_dict
        assert "total" in result_dict["summary"]

    def test_is_healthy(self):
        """Test is_healthy method."""
        checker = HealthChecker()
        # First call should run check
        is_healthy = checker.is_healthy()
        assert isinstance(is_healthy, bool)

    def test_get_last_result(self):
        """Test getting last health check result."""
        checker = HealthChecker()
        assert checker.get_last_result() is None

        checker.check()
        last_result = checker.get_last_result()
        assert last_result is not None

    def test_register_custom_check(self):
        """Test registering a custom health check."""
        checker = HealthChecker()
        initial_count = len(checker._checks)

        def custom_check() -> HealthCheckResult:
            return HealthCheckResult(
                name="custom",
                status=HealthStatus.HEALTHY,
                message="Custom check OK",
            )

        checker.register_check(custom_check)
        assert len(checker._checks) == initial_count + 1

    @pytest.mark.asyncio
    async def test_check_async(self):
        """Test async health check."""
        checker = HealthChecker()
        result = await checker.check_async()

        assert result.status in [
            HealthStatus.HEALTHY,
            HealthStatus.DEGRADED,
            HealthStatus.UNHEALTHY,
        ]


class TestHealthStatus:
    """Test suite for HealthStatus enum."""

    def test_status_values(self):
        """Test that status enum has expected values."""
        assert HealthStatus.HEALTHY.value == "healthy"
        assert HealthStatus.DEGRADED.value == "degraded"
        assert HealthStatus.UNHEALTHY.value == "unhealthy"

    def test_status_is_string(self):
        """Test that status can be used as string."""
        assert str(HealthStatus.HEALTHY) == "HealthStatus.HEALTHY"
        assert HealthStatus.HEALTHY == "healthy"