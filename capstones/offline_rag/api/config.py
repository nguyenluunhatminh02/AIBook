"""Application configuration sourced from environment variables.

All tunables are exposed as ``RAG_*`` environment variables so the service can
be reconfigured without code changes. Values are validated eagerly: an invalid
value raises :class:`ValueError` at startup instead of failing at request time.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache

#: Application version exposed through health checks and OpenAPI.
APP_VERSION = "1.0.0"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _read_str(env: Mapping[str, str], name: str, default: str) -> str:
    """Return ``env[name]`` or ``default`` when unset/empty."""
    value = env.get(name)
    return default if value is None or value == "" else value


def _read_int(env: Mapping[str, str], name: str, default: int) -> int:
    """Parse ``env[name]`` as int, falling back to ``default``."""
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be an integer, got {raw!r}"
        ) from exc


def _read_float(env: Mapping[str, str], name: str, default: float) -> float:
    """Parse ``env[name]`` as float, falling back to ``default``."""
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be a number, got {raw!r}"
        ) from exc


def _read_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    """Parse ``env[name]`` as a boolean (1/true/yes/on)."""
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Environment variable {name} must be a boolean "
        f"(one of {sorted(_TRUE_VALUES | _FALSE_VALUES)}), got {raw!r}"
    )


@dataclass(frozen=True)
class Settings:
    """Immutable service configuration.

    Attributes:
        app_name: Human-readable service name used in OpenAPI metadata.
        app_version: Semantic version reported by ``/health`` and OpenAPI.
        host: Bind host used by the ``__main__`` entry point.
        port: Bind port used by the ``__main__`` entry point.
        log_level: Python logging level name (e.g. ``INFO``, ``DEBUG``).
        docs_enabled: Whether ``/docs``, ``/redoc`` and ``/openapi.json`` are served.
        pipeline_target: Pipeline loader spec, ``"stub"`` or ``module:attr``.
        default_top_k: Retrieval depth used when the request omits ``top_k``.
        max_top_k: Maximum accepted ``top_k`` (validated in the endpoint).
        max_question_length: Maximum accepted question length (validated in the
            endpoint; the Pydantic schema enforces a looser hard cap).
        cache_enabled: Toggle for the in-process response cache.
        cache_ttl_seconds: Time-to-live for cached query responses.
        cache_max_entries: Maximum number of cached responses (LRU eviction).
    """

    app_name: str = "Offline RAG Assistant"
    app_version: str = APP_VERSION
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    docs_enabled: bool = True
    pipeline_target: str = "stub"
    default_top_k: int = 4
    max_top_k: int = 20
    max_question_length: int = 2000
    cache_enabled: bool = True
    cache_ttl_seconds: float = 300.0
    cache_max_entries: int = 1024
    # Reserved for future use; keeps dataclass non-empty-field symmetry clear.
    _extra: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Build settings from environment variables.

        Args:
            environ: Mapping to read from; defaults to :data:`os.environ`.

        Returns:
            Validated :class:`Settings` instance.

        Raises:
            ValueError: If any present variable has an unparsable value.
        """
        env = os.environ if environ is None else environ
        settings = cls(
            app_name=_read_str(env, "RAG_APP_NAME", cls.app_name),
            app_version=APP_VERSION,
            host=_read_str(env, "RAG_HOST", cls.host),
            port=_read_int(env, "RAG_PORT", cls.port),
            log_level=_read_str(env, "RAG_LOG_LEVEL", cls.log_level).upper(),
            docs_enabled=_read_bool(env, "RAG_DOCS_ENABLED", cls.docs_enabled),
            pipeline_target=_read_str(env, "RAG_PIPELINE_TARGET", cls.pipeline_target),
            default_top_k=_read_int(env, "RAG_DEFAULT_TOP_K", cls.default_top_k),
            max_top_k=_read_int(env, "RAG_MAX_TOP_K", cls.max_top_k),
            max_question_length=_read_int(
                env, "RAG_MAX_QUESTION_LENGTH", cls.max_question_length
            ),
            cache_enabled=_read_bool(env, "RAG_CACHE_ENABLED", cls.cache_enabled),
            cache_ttl_seconds=_read_float(
                env, "RAG_CACHE_TTL_SECONDS", cls.cache_ttl_seconds
            ),
            cache_max_entries=_read_int(
                env, "RAG_CACHE_MAX_ENTRIES", cls.cache_max_entries
            ),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        """Cross-check numeric invariants.

        Raises:
            ValueError: If a bound is non-positive or inconsistent.
        """
        if self.port < 1 or self.port > 65535:
            raise ValueError(f"RAG_PORT must be in [1, 65535], got {self.port}")
        if self.default_top_k < 1:
            raise ValueError(
                f"RAG_DEFAULT_TOP_K must be >= 1, got {self.default_top_k}"
            )
        if self.max_top_k < self.default_top_k:
            raise ValueError(
                "RAG_MAX_TOP_K must be >= RAG_DEFAULT_TOP_K "
                f"({self.max_top_k} < {self.default_top_k})"
            )
        if self.max_question_length < 1:
            raise ValueError(
                f"RAG_MAX_QUESTION_LENGTH must be >= 1, got {self.max_question_length}"
            )
        if self.cache_ttl_seconds <= 0:
            raise ValueError(
                f"RAG_CACHE_TTL_SECONDS must be > 0, got {self.cache_ttl_seconds}"
            )
        if self.cache_max_entries < 1:
            raise ValueError(
                f"RAG_CACHE_MAX_ENTRIES must be >= 1, got {self.cache_max_entries}"
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton (cached).

    Call :func:`get_settings.cache_clear` in tests after mutating the
    environment.
    """
    return Settings.from_env()
