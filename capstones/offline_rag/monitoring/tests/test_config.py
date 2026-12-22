"""Tests for monitoring configuration."""

import os
import pytest
from monitoring.config import MonitoringConfig


class TestMonitoringConfig:
    """Test suite for MonitoringConfig."""

    def test_default_values(self):
        """Test that default values are set correctly."""
        config = MonitoringConfig()
        assert config.log_level == "INFO"
        assert config.log_format == "json"
        assert config.metrics_enabled is True
        assert config.metrics_port == 9090
        assert config.slo_p95_latency_seconds == 2.0
        assert config.slo_availability_percent == 99.0
        assert config.environment == "development"

    def test_from_env(self, monkeypatch):
        """Test loading configuration from environment variables."""
        monkeypatch.setenv("MON_LOG_LEVEL", "DEBUG")
        monkeypatch.setenv("MON_LOG_FORMAT", "console")
        monkeypatch.setenv("MON_METRICS_PORT", "8080")
        monkeypatch.setenv("MON_SLO_P95_LATENCY", "1.5")
        monkeypatch.setenv("MON_ENVIRONMENT", "production")

        config = MonitoringConfig.from_env()

        assert config.log_level == "DEBUG"
        assert config.log_format == "console"
        assert config.metrics_port == 8080
        assert config.slo_p95_latency_seconds == 1.5
        assert config.environment == "production"

    def test_invalid_log_level(self, monkeypatch):
        """Test that invalid log level raises ValueError."""
        monkeypatch.setenv("MON_LOG_LEVEL", "INVALID")
        with pytest.raises(ValueError, match="Invalid log level"):
            MonitoringConfig()

    def test_invalid_log_format(self, monkeypatch):
        """Test that invalid log format raises ValueError."""
        monkeypatch.setenv("MON_LOG_FORMAT", "xml")
        with pytest.raises(ValueError, match="Invalid log format"):
            MonitoringConfig()

    def test_invalid_metrics_port(self, monkeypatch):
        """Test that invalid metrics port raises ValueError."""
        monkeypatch.setenv("MON_METRICS_PORT", "99999")
        with pytest.raises(ValueError, match="Invalid metrics port"):
            MonitoringConfig()

    def test_invalid_slo_latency(self, monkeypatch):
        """Test that negative SLO latency raises ValueError."""
        monkeypatch.setenv("MON_SLO_P95_LATENCY", "-1.0")
        with pytest.raises(ValueError, match="SLO p95 latency must be positive"):
            MonitoringConfig()

    def test_invalid_slo_availability(self, monkeypatch):
        """Test that invalid SLO availability raises ValueError."""
        monkeypatch.setenv("MON_SLO_AVAILABILITY", "150.0")
        with pytest.raises(ValueError, match="SLO availability must be between"):
            MonitoringConfig()

    def test_to_dict(self):
        """Test converting config to dictionary."""
        config = MonitoringConfig()
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert "log_level" in config_dict
        assert "metrics_port" in config_dict
        assert "slo_p95_latency_seconds" in config_dict

    def test_frozen_config(self):
        """Test that config is immutable."""
        config = MonitoringConfig()
        with pytest.raises(AttributeError):
            config.log_level = "DEBUG"  # type: ignore[misc]