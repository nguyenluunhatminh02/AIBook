"""
SLO (Service Level Objective) tracking and reporting.

Defines SLOs for the RAG assistant and tracks compliance
over configurable time windows.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from monitoring.config import MonitoringConfig
from monitoring.logging import get_logger
from monitoring.metrics import get_metrics

logger = get_logger(__name__)


@dataclass
class SLODefinition:
    """Definition of a Service Level Objective.

    Attributes:
        name: Human-readable name of the SLO.
        description: Detailed description of what the SLO measures.
        target_value: Target value for the SLO.
        metric_type: Type of metric ('latency', 'availability', 'error_rate').
        window_seconds: Time window for evaluation.
        threshold: Threshold for breach detection (e.g., p95 latency in seconds).
    """

    name: str
    description: str
    target_value: float
    metric_type: str
    window_seconds: int
    threshold: Optional[float] = None

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialization.

        Returns:
            Dictionary representation of the SLO definition.
        """
        return {
            "name": self.name,
            "description": self.description,
            "target_value": self.target_value,
            "metric_type": self.metric_type,
            "window_seconds": self.window_seconds,
            "threshold": self.threshold,
        }


@dataclass
class SLOMeasurement:
    """A single SLO measurement.

    Attributes:
        timestamp: Unix timestamp of the measurement.
        value: Measured value.
        breached: Whether this measurement breached the SLO.
        details: Additional details about the measurement.
    """

    timestamp: float
    value: float
    breached: bool
    details: dict[str, object] = field(default_factory=dict)


@dataclass
class SLOStatus:
    """Current status of an SLO.

    Attributes:
        definition: The SLO definition.
        current_value: Current measured value.
        target_value: Target value from the definition.
        compliant: Whether the SLO is currently met.
        compliance_percent: Percentage of measurements within target.
        total_measurements: Total number of measurements in the window.
        breaches: Number of breaches in the window.
        last_updated: Timestamp of the last measurement.
    """

    definition: SLODefinition
    current_value: float
    target_value: float
    compliant: bool
    compliance_percent: float
    total_measurements: int
    breaches: int
    last_updated: float

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialization.

        Returns:
            Dictionary representation of the SLO status.
        """
        return {
            "name": self.definition.name,
            "description": self.definition.description,
            "current_value": round(self.current_value, 4),
            "target_value": self.target_value,
            "compliant": self.compliant,
            "compliance_percent": round(self.compliance_percent, 2),
            "total_measurements": self.total_measurements,
            "breaches": self.breaches,
            "last_updated": self.last_updated,
            "metric_type": self.definition.metric_type,
            "window_seconds": self.definition.window_seconds,
        }


class SLOTracker:
    """Tracks SLO compliance over time.

    Maintains a rolling window of measurements and computes
    compliance statistics for each defined SLO.
    """

    def __init__(self, config: Optional[MonitoringConfig] = None) -> None:
        """Initialize the SLO tracker.

        Args:
            config: Monitoring configuration. If None, loads from environment.
        """
        self.config = config or MonitoringConfig.from_env()
        self._slos: dict[str, SLODefinition] = {}
        self._measurements: dict[str, deque[SLOMeasurement]] = {}
        self._metrics = get_metrics()

        # Register default SLOs based on the capstone requirements
        self.register_slo(
            SLODefinition(
                name="search_latency_p95",
                description="p95 latency for /search endpoint must be < 500ms",
                target_value=0.5,
                metric_type="latency",
                window_seconds=self.config.slo_window_seconds,
                threshold=0.5,
            )
        )

        self.register_slo(
            SLODefinition(
                name="ask_latency_p95_gpu",
                description="p95 latency for /ask endpoint on GPU must be < 6s",
                target_value=6.0,
                metric_type="latency",
                window_seconds=self.config.slo_window_seconds,
                threshold=6.0,
            )
        )

        self.register_slo(
            SLODefinition(
                name="ask_latency_p95_cpu",
                description="p95 latency for /ask endpoint on CPU must be < 15s",
                target_value=15.0,
                metric_type="latency",
                window_seconds=self.config.slo_window_seconds,
                threshold=15.0,
            )
        )

        self.register_slo(
            SLODefinition(
                name="availability",
                description="Service availability must be > 99%",
                target_value=99.0,
                metric_type="availability",
                window_seconds=self.config.slo_window_seconds,
            )
        )

        self.register_slo(
            SLODefinition(
                name="health_check_latency",
                description="/health endpoint must respond < 100ms",
                target_value=0.1,
                metric_type="latency",
                window_seconds=self.config.slo_window_seconds,
                threshold=0.1,
            )
        )

    def register_slo(self, slo: SLODefinition) -> None:
        """Register a new SLO definition.

        Args:
            slo: The SLO definition to register.
        """
        self._slos[slo.name] = slo
        self._measurements[slo.name] = deque()
        logger.info("Registered SLO: %s (target: %s)", slo.name, slo.target_value)

    def record_latency(
        self,
        slo_name: str,
        latency_seconds: float,
        endpoint: str = "",
        **details: object,
    ) -> bool:
        """Record a latency measurement for an SLO.

        Args:
            slo_name: Name of the SLO to record against.
            latency_seconds: Measured latency in seconds.
            endpoint: API endpoint that was called.
            **details: Additional details about the measurement.

        Returns:
            True if the measurement breached the SLO, False otherwise.

        Raises:
            KeyError: If the SLO is not registered.
        """
        if slo_name not in self._slos:
            raise KeyError(f"SLO not registered: {slo_name}")

        slo = self._slos[slo_name]
        threshold = slo.threshold or slo.target_value
        breached = latency_seconds > threshold

        measurement = SLOMeasurement(
            timestamp=time.time(),
            value=latency_seconds,
            breached=breached,
            details={"endpoint": endpoint, **details},
        )

        self._measurements[slo_name].append(measurement)
        self._cleanup_old_measurements(slo_name)

        if breached:
            self._metrics.record_slo_latency_breach(endpoint=endpoint)
            logger.warning(
                "SLO breach: %s latency %.3fs exceeded threshold %.3fs",
                slo_name,
                latency_seconds,
                threshold,
            )

        return breached

    def record_availability(self, available: bool) -> None:
        """Record an availability check.

        Args:
            available: Whether the service was available.
        """
        slo_name = "availability"
        if slo_name not in self._slos:
            return

        measurement = SLOMeasurement(
            timestamp=time.time(),
            value=1.0 if available else 0.0,
            breached=not available,
            details={"available": available},
        )

        self._measurements[slo_name].append(measurement)
        self._cleanup_old_measurements(slo_name)

    def _cleanup_old_measurements(self, slo_name: str) -> None:
        """Remove measurements outside the SLO window.

        Args:
            slo_name: Name of the SLO to clean up.
        """
        if slo_name not in self._measurements or slo_name not in self._slos:
            return

        slo = self._slos[slo_name]
        cutoff = time.time() - slo.window_seconds
        measurements = self._measurements[slo_name]

        while measurements and measurements[0].timestamp < cutoff:
            measurements.popleft()

    def get_status(self, slo_name: str) -> SLOStatus:
        """Get the current status of an SLO.

        Args:
            slo_name: Name of the SLO to check.

        Returns:
            Current SLO status.

        Raises:
            KeyError: If the SLO is not registered.
        """
        if slo_name not in self._slos:
            raise KeyError(f"SLO not registered: {slo_name}")

        slo = self._slos[slo_name]
        measurements = list(self._measurements.get(slo_name, []))

        if not measurements:
            return SLOStatus(
                definition=slo,
                current_value=0.0,
                target_value=slo.target_value,
                compliant=True,
                compliance_percent=100.0,
                total_measurements=0,
                breaches=0,
                last_updated=time.time(),
            )

        self._cleanup_old_measurements(slo_name)
        measurements = list(self._measurements[slo_name])

        if slo.metric_type == "latency":
            # Calculate p95 latency
            values = sorted([m.value for m in measurements])
            p95_index = int(len(values) * 0.95)
            current_value = values[min(p95_index, len(values) - 1)]
            compliant = current_value <= slo.target_value
            breaches = sum(1 for m in measurements if m.breached)
            compliance_percent = (
                (len(measurements) - breaches) / len(measurements) * 100
            )
        elif slo.metric_type == "availability":
            # Calculate availability percentage
            available_count = sum(1 for m in measurements if m.value > 0)
            current_value = (available_count / len(measurements)) * 100
            compliant = current_value >= slo.target_value
            breaches = sum(1 for m in measurements if m.breached)
            compliance_percent = current_value
        else:
            # Generic: average value
            current_value = sum(m.value for m in measurements) / len(measurements)
            compliant = current_value <= slo.target_value
            breaches = sum(1 for m in measurements if m.breached)
            compliance_percent = (
                (len(measurements) - breaches) / len(measurements) * 100
            )

        last_updated = max(m.timestamp for m in measurements) if measurements else time.time()

        return SLOStatus(
            definition=slo,
            current_value=current_value,
            target_value=slo.target_value,
            compliant=compliant,
            compliance_percent=compliance_percent,
            total_measurements=len(measurements),
            breaches=breaches,
            last_updated=last_updated,
        )

    def get_all_statuses(self) -> list[SLOStatus]:
        """Get the current status of all SLOs.

        Returns:
            List of SLO statuses.
        """
        return [self.get_status(name) for name in self._slos]

    def is_compliant(self, slo_name: str) -> bool:
        """Quick check if an SLO is currently compliant.

        Args:
            slo_name: Name of the SLO to check.

        Returns:
            True if the SLO is currently met.
        """
        status = self.get_status(slo_name)
        return status.compliant

    def get_compliance_report(self) -> dict[str, object]:
        """Generate a comprehensive SLO compliance report.

        Returns:
            Dictionary containing the full compliance report.
        """
        statuses = self.get_all_statuses()
        all_compliant = all(s.compliant for s in statuses)

        return {
            "timestamp": time.time(),
            "overall_compliant": all_compliant,
            "slos": [s.to_dict() for s in statuses],
            "summary": {
                "total": len(statuses),
                "compliant": sum(1 for s in statuses if s.compliant),
                "breached": sum(1 for s in statuses if not s.compliant),
            },
        }