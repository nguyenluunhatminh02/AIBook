"""Thread-safe in-process TTL + LRU response cache.

The cache stores already-serialized payloads so a hit avoids re-running the
RAG pipeline entirely. Eviction is LRU once ``max_entries`` is exceeded, and
expired entries are purged opportunistically on reads/writes.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from threading import Lock
from typing import Generic, TypeVar

V = TypeVar("V")


class TTLCache(Generic[V]):
    """Bounded key-value cache with per-entry TTL and LRU eviction.

    Args:
        max_entries: Maximum number of live entries (>= 1).
        ttl_seconds: Time-to-live for each entry in seconds (> 0).
        clock: Monotonic clock, injectable for tests.

    Raises:
        ValueError: If ``max_entries`` or ``ttl_seconds`` are not positive.
    """

    def __init__(
        self,
        max_entries: int = 1024,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        if ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be > 0, got {ttl_seconds}")
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = Lock()
        self._data: OrderedDict[Hashable, tuple[V, float]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @property
    def ttl_seconds(self) -> float:
        """Configured time-to-live in seconds."""
        return self._ttl_seconds

    def get(self, key: Hashable) -> V | None:
        """Return the live value for ``key`` or ``None``.

        Expired entries are removed and counted as misses.
        """
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self._misses += 1
                return None
            value, expires_at = entry
            if expires_at <= self._clock():
                del self._data[key]
                self._misses += 1
                return None
            self._data.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: Hashable, value: V) -> None:
        """Insert or refresh ``key``, evicting the least-recently-used entry."""
        with self._lock:
            expires_at = self._clock() + self._ttl_seconds
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (value, expires_at)
            self._purge_expired_locked()
            while len(self._data) > self._max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        """Drop every entry and reset hit/miss counters."""
        with self._lock:
            self._data.clear()
            self._hits = 0
            self._misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def stats(self) -> dict[str, float | int]:
        """Return a snapshot of cache counters for health/metrics endpoints."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total else 0.0
            return {
                "size": len(self._data),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(hit_rate, 4),
                "ttl_seconds": self._ttl_seconds,
                "max_entries": self._max_entries,
            }

    def _purge_expired_locked(self) -> None:
        """Remove expired entries; caller must hold the lock."""
        now = self._clock()
        expired = [key for key, (_, exp) in self._data.items() if exp <= now]
        for key in expired:
            del self._data[key]
