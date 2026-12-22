"""Lightweight in-process metrics registry (no external dependencies).

Counters and latency samples are kept under a lock so the registry is safe to
use from concurrent request handlers. Latency samples are bounded to the most
recent ``max_samples`` observations to keep memory flat.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Any


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolation percentile of an already-sorted list.

    Args:
        sorted_values: Ascending sample list.
        pct: Percentile in ``[0, 100]``.

    Returns:
        The interpolated percentile, or ``0.0`` for an empty list.
    """
    if not sorted_values:
        return 0.0
    if pct <= 0:
        return sorted_values[0]
    if pct >= 100:
        return sorted_values[-1]
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[int(rank)]
    weight = rank - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


class MetricsRegistry:
    """Thread-safe counters plus bounded latency reservoirs.

    Args:
        max_samples: Maximum latency samples retained per reservoir.
    """

    def __init__(self, max_samples: int = 1000) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {}
        self._latencies: dict[str, deque[float]] = {}
        self._max_samples = max_samples
        self._started_at = time.time()

    @property
    def started_at(self) -> float:
        """Unix timestamp when the registry was created."""
        return self._started_at

    def inc(self, name: str, amount: int = 1) -> None:
        """Increment counter ``name`` by ``amount`` (default 1)."""
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + amount

    def counter_value(self, name: str) -> int:
        """Return the current value of counter ``name`` (0 if unseen)."""
        with self._lock:
            return self._counters.get(name, 0)

    def observe(self, reservoir: str, value_ms: float) -> None:
        """Record a latency sample into the named reservoir."""
        with self._lock:
            samples = self._latencies.get(reservoir)
            if samples is None:
                samples = deque(maxlen=self._max_samples)
                self._latencies[reservoir] = samples
            samples.append(value_ms)

    def latency_stats(self, reservoir: str) -> dict[str, float | int]:
        """Return count/avg/p95/max for a latency reservoir."""
        with self._lock:
            samples = list(self._latencies.get(reservoir, ()))
        if not samples:
            return {"count": 0, "avg": 0.0, "p95": 0.0, "max": 0.0}
        ordered = sorted(samples)
        return {
            "count": len(ordered),
            "avg": round(sum(ordered) / len(ordered), 3),
            "p95": round(_percentile(ordered, 95.0), 3),
            "max": round(ordered[-1], 3),
        }

    def snapshot(self) -> dict[str, Any]:
        """Return a full JSON-serializable snapshot of all metrics."""
        with self._lock:
            counters = dict(self._counters)
            uptime = max(0.0, time.time() - self._started_at)
        return {
            "uptime_seconds": round(uptime, 3),
            "counters": counters,
            "latency_ms": {
                name: self.latency_stats(name) for name in ("request", "pipeline")
            },
        }

    def to_prometheus(self, extra_gauges: dict[str, float] | None = None) -> str:
        """Render metrics in Prometheus text exposition format.

        Args:
            extra_gauges: Additional gauge name -> value pairs (e.g. cache size).

        Returns:
            Prometheus text payload ending with a newline.
        """
        snap = self.snapshot()
        lines: list[str] = []
        for name, value in sorted(snap["counters"].items()):
            metric = f"rag_api_{name}"
            lines.append(f"# TYPE {metric} counter")
            lines.append(f"{metric} {value}")
        for reservoir, stats in sorted(snap["latency_ms"].items()):
            for stat in ("avg", "p95", "max"):
                metric = f"rag_api_{reservoir}_latency_{stat}_ms"
                lines.append(f"# TYPE {metric} gauge")
                lines.append(f"{metric} {stats[stat]}")
        uptime_metric = "rag_api_uptime_seconds"
        lines.append(f"# TYPE {uptime_metric} gauge")
        lines.append(f"{uptime_metric} {snap['uptime_seconds']}")
        for name, value in sorted((extra_gauges or {}).items()):
            metric = f"rag_api_{name}"
            lines.append(f"# TYPE {metric} gauge")
            lines.append(f"{metric} {value}")
        return "\n".join(lines) + "\n"
