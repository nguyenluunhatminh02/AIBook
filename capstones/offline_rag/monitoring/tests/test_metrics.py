"""Tests for Prometheus metrics."""

import pytest
from monitoring.config import MonitoringConfig
from monitoring.metrics import MetricsRegistry, get_metrics


class TestMetricsRegistry:
    """Test suite for MetricsRegistry."""

    def test_initialization(self):
        """Test that metrics registry initializes correctly."""
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()
        assert registry._initialized is True

    def test_idempotent_initialization(self):
        """Test that multiple initialize calls are safe."""
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()
        registry.initialize()  # Should not raise
        assert registry._initialized is True

    def test_record_query_latency(self):
        """Test recording query latency."""
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()

        # Should not raise
        registry.record_query_latency(1.5, endpoint="/search", method="POST")

    def test_record_cache_hit(self):
        """Test recording cache hits."""
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()

        registry.record_cache_hit(cache_type="query")
        registry.record_cache_hit(cache_type="retrieval")

    def test_record_cache_miss(self):
        """Test recording cache misses."""
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()

        registry.record_cache_miss(cache_type="query")

    def test_record_retrieval_score(self):
        """Test recording retrieval scores."""
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()

        registry.record_retrieval_score(0.85)
        registry.record_retrieval_score(0.92)

    def test_record_query(self):
        """Test recording completed queries."""
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()

        registry.record_query(endpoint="/search", status="success")
        registry.record_query(endpoint="/ask", status="error")

    def test_record_error(self):
        """Test recording errors."""
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()

        registry.record_error(error_type="timeout", endpoint="/search")

    def test_set_active_queries(self):
        """Test setting active query count."""
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()

        registry.set_active_queries(5)
        registry.set_active_queries(0)

    def test_get_metrics_singleton(self):
        """Test that get_metrics returns a singleton."""
        metrics1 = get_metrics()
        metrics2 = get_metrics()
        assert metrics1 is metrics2

    def test_metrics_disabled(self, monkeypatch):
        """Test that metrics can be disabled via config."""
        monkeypatch.setenv("MON_METRICS_ENABLED", "false")
        config = MonitoringConfig()
        registry = MetricsRegistry(config=config)
        registry.initialize()

        # Should not raise even when disabled
        registry.record_query_latency(1.0)


class TestMetricsWithPrometheus:
    """Test metrics with actual Prometheus client if available."""

    @pytest.fixture
    def registry(self):
        """Create a test metrics registry."""
        config = MonitoringConfig()
        reg = MetricsRegistry(config=config)
        reg.initialize()
        return reg

    def test_get_metrics_output(self, registry):
        """Test getting metrics output."""
        output = registry.get_metrics_output()
        assert isinstance(output, bytes)

    def test_get_metrics_content_type(self, registry):
        """Test getting metrics content type."""
        content_type = registry.get_metrics_content_type()
        assert isinstance(content_type, str)
        assert "text" in content_type or "plain" in content_type