"""Domain exceptions mapped onto HTTP responses by the FastAPI handlers."""

from __future__ import annotations


class RAGAPIError(Exception):
    """Base class for errors that should surface as structured API responses.

    Attributes:
        status_code: HTTP status code the handler should return.
        code: Stable machine-readable error identifier.
        message: Human-readable summary safe to expose to clients.
        detail: Optional extra context (never contains stack traces).
    """

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


class InvalidRequestError(RAGAPIError):
    """Semantic validation failure that Pydantic cannot catch (422)."""

    status_code = 422
    code = "invalid_request"


class PipelineUnavailableError(RAGAPIError):
    """The RAG pipeline is missing or failed to load (503)."""

    status_code = 503
    code = "pipeline_unavailable"


class PipelineExecutionError(RAGAPIError):
    """The pipeline raised while answering a query (502)."""

    status_code = 502
    code = "pipeline_execution_error"
