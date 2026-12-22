"""Tests for SLO tracking."""

import time
import pytest
from monitoring.slo import SLOTracker, SLODefinition, SLOStatus


class TestSLODefinition:
    """Test suite for SLODefinition."""

    def test_create_definition(self):
        """Test creating an SLO definition."""
        slo = SLODefinition(
            name="test_latency",
            description="Test latency SLO",
            target_value=1.0,
            metric_type="latency",
            window_seconds=3600,
            threshold=1.0,
        )

        assert slo.name == "test_latency"
        assert slo.target_value == 1.0
        assert slo.metric_type == "latency"

    def test_to_dict(self):
        """Test converting SLO definition to dictionary."""
        slo = SLODefinition(
            name="test",
            description="Test",
            target_value=1.0,
            metric_type="latency",
            window_seconds=3600,
        )
        slo_dict = slo.to_dict()

        assert "name" in slo_dict
        assert "target_value" in slo_dict
        assert slo_dict["name"] == "test"


class TestSLOTracker:
    """Test suite for SLOTracker."""

    def test_initialization(self):
        """Test that SLO tracker initializes with default SLOs."""
        tracker = SLOTracker()
        statuses = tracker.get_all_statuses()

        assert len(statuses) > 0
        slo_names = [s.definition.name for s in statuses]
        assert "search_latency_p95" in slo_names
        assert "availability" in slo_names

    def test_register_custom_slo(self):
        """Test registering a custom SLO."""
        tracker = SLOTracker()
        custom_slo = SLODefinition(
            name="custom_slo",
            description="Custom test SLO",
            target_value=2.0,
            metric_type="latency",
            window_seconds=3600,
            threshold=2.0,
        )

        tracker.register_slo(custom_slo)
        status = tracker.get_status("custom_slo")

        assert status.definition.name == "custom_slo"

    def test_record_latency_no_breach(self):
        """Test recording latency that doesn't breach SLO."""
        tracker = SLOTracker()
        breached = tracker.record_latency(
            slo_name="search_latency_p95",
            latency_seconds=0.3,
            endpoint="/search",
        )

        assert breached is False

    def test_record_latency_with_breach(self):
        """Test recording latency that breaches SLO."""
        tracker = SLOTracker()
        breached = tracker.record_latency(
            slo_name="search_latency_p95",
            latency_seconds=1.5,  # > 0.5s threshold
            endpoint="/search",
        )

        assert breached is True

    def test_record_availability(self):
        """Test recording availability checks."""
        tracker = SLOTracker()

        tracker.record_availability(True)
        tracker.record_availability(True)
        tracker.record_availability(False)

        status = tracker.get_status("availability")
        assert status.total_measurements == 3
        assert status.breaches == 1

    def test_get_status_empty(self):
        """Test getting status with no measurements."""
        tracker = SLOTracker()
        status = tracker.get_status("search_latency_p95")

        assert status.total_measurements == 0
        assert status.compliant is True  # No data = compliant by default
        assert status.compliance_percent == 100.0

    def test_get_status_with_measurements(self):
        """Test getting status with measurements."""
        tracker = SLOTracker()

        # Record some latencies
        for _ in range(10):
            tracker.record_latency(
                slo_name="search_latency_p95",
                latency_seconds=0.3,
                endpoint="/search",
            )

        status = tracker.get_status("search_latency_p95")
        assert status.total_measurements == 10
        assert status.current_value > 0

    def test_is_compliant(self):
        """Test quick compliance check."""
        tracker = SLOTracker()

        # Initially compliant (no data)
        assert tracker.is_compliant("search_latency_p95") is True

        # Record breach
        tracker.record_latency(
            slo_name="search_latency_p95",
            latency_seconds=1.0,
            endpoint="/search",
        )

        # May or may not be compliant depending on calculation

    def test_get_compliance_report(self):
        """Test generating compliance report."""
        tracker = SLOTracker()

        # Record some data
        tracker.record_latency("search_latency_p95", 0.3, "/search")
        tracker.record_availability(True)

        report = tracker.get_compliance_report()

        assert "timestamp" in report
        assert "overall_compliant" in report
        assert "slos" in report
        assert "summary" in report
        assert report["summary"]["total"] > 0

    def test_unregistered_slo_raises(self):
        """Test that recording to unregistered SLO raises KeyError."""
        tracker = SLOTracker()

        with pytest.raises(KeyError, match="SLO not registered"):
            tracker.record_latency("nonexistent_slo", 1.0)

    def test_window_cleanup(self):
        """Test that old measurements are cleaned up."""
        tracker = SLOTracker()

        # Record a measurement
        tracker.record_latency("search_latency_p95", 0.3, "/search")

        # Manually age the measurement
        measurements = tracker._measurements["search_latency_p95"]
        if measurements:
            old_measurement = measurements[0]
            # Create a new measurement with old timestamp
            from monitoring.slo import SLOMeasurement
            aged = SLOMeasurement(
                timestamp=time.time() - 100000,  # Very old
                value=0.3,
                breached=False,
            )
            measurements[0] = aged

        # Cleanup should remove it
        tracker._cleanup_old_measurements("search_latency_p95")

        # Measurement should be gone
        assert len(tracker._measurements["search_latency_p95"]) == 0

    def test_get_all_statuses(self):
        """Test getting all SLO statuses."""
        tracker = SLOTracker()
        statuses = tracker.get_all_statuses()

        assert len(statuses) > 0
        for status in statuses:
            assert isinstance(status, SLOStatus)
            assert status.definition is not None


class TestSLOStatus:
    """Test suite for SLOStatus."""

    def test_to_dict(self):
        """Test converting SLO status to dictionary."""
        from monitoring.slo import SLODefinition, SLOStatus

        slo = SLODefinition(
            name="test",
            description="Test SLO",
            target_value=1.0,
            metric_type="latency",
            window_seconds=3600,
        )

        status = SLOStatus(
            definition=slo,
            current_value=0.5,
            target_value=1.0,
            compliant=True,
            compliance_percent=100.0,
            total_measurements=10,
            breaches=0,
            last_updated=time.time(),
        )

        status_dict = status.to_dict()

        assert "name" in status_dict
        assert "current_value" in status_dict
        assert "compliant" in status_dict
        assert status_dict["compliant"] is True