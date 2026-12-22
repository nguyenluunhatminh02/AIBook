"""Grounded answer generation with citation validation.

Two backends:

* :class:`MockGenerator` — deterministic extractive answers for demos/tests.
  Refuses (Vietnamese refusal phrase) when there is no evidence, so the
  refusal path is testable without any model.
* :class:`OllamaGenerator` — local LLM via the Ollama HTTP API
  (``/api/chat``), temperature 0, fully offline once the model is pulled.

Both produce :class:`~core.models.GenerationResult` whose ``citations`` are
validated against the actual ``[Sn]`` marks in the answer — a ``[Sn]`` that
does not resolve is reported, never silently trusted.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from typing import Protocol

from .exceptions import GenerationError
from .models import GenerationResult, RetrievedChunk

__all__ = [
    "REFUSAL_PHRASE",
    "GenerationBackend",
    "MockGenerator",
    "OllamaGenerator",
    "build_context_block",
    "build_prompt",
    "validate_citations",
]

logger = logging.getLogger(__name__)

# The frozen Vietnamese refusal phrase for out-of-corpus questions.
REFUSAL_PHRASE = "Không có đủ dữ liệu để trả lời câu hỏi này."

_CITATION_RE = re.compile(r"\[S(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class GenerationBackend(Protocol):
    """Interface implemented by every generation backend."""

    @property
    def name(self) -> str:
        """Backend name reported in results/stats."""
        ...

    def generate(self, question: str, contexts: Sequence[RetrievedChunk]) -> GenerationResult:
        """Answer ``question`` grounded in ``contexts``.

        Args:
            question: User question (non-blank).
            contexts: Retrieved chunks, best first (may be empty → refusal).

        Returns:
            The generation result with validated citations.

        Raises:
            GenerationError: If the backend fails to produce an answer.
        """
        ...


def validate_citations(answer: str, n_contexts: int) -> tuple[list[int], list[int]]:
    """Extract and validate ``[Sn]`` citation marks in an answer.

    Args:
        answer: Generated answer text.
        n_contexts: Number of supplied contexts (valid indices are 1..n).

    Returns:
        ``(valid, dangling)`` — de-duplicated index lists in order of
        appearance. ``dangling`` contains marks outside ``1..n``.
    """
    valid: list[int] = []
    dangling: list[int] = []
    seen_valid: set[int] = set()
    seen_dangling: set[int] = set()
    for match in _CITATION_RE.finditer(answer):
        index = int(match.group(1))
        if 1 <= index <= n_contexts:
            if index not in seen_valid:
                valid.append(index)
                seen_valid.add(index)
        elif index not in seen_dangling:
            dangling.append(index)
            seen_dangling.add(index)
    return valid, dangling


def build_context_block(contexts: Sequence[RetrievedChunk]) -> str:
    """Render contexts as a numbered ``[Sn]`` block for the prompt.

    Args:
        contexts: Retrieved chunks, best first.

    Returns:
        The formatted context block (empty string when no contexts).
    """
    parts: list[str] = []
    for i, item in enumerate(contexts, start=1):
        source = item.chunk.source
        preview = item.chunk.text.strip()
        parts.append(f"[S{i}] (source: {source}, chunk: {item.chunk.chunk_id})\n{preview}")
    return "\n\n".join(parts)


def build_prompt(question: str, contexts: Sequence[RetrievedChunk]) -> str:
    """Build the grounded cite-or-refuse prompt.

    Args:
        question: User question.
        contexts: Retrieved chunks, best first.

    Returns:
        The full prompt string sent to the LLM.
    """
    context_block = build_context_block(contexts)
    return (
        "Bạn là trợ lý RAG hoàn toàn offline. Chỉ được trả lời DỰA TRÊN ngữ cảnh sau.\n"
        "- Mỗi câu trần thuật phải kèm citation dạng [S1], [S2] ... khớp với ngữ cảnh.\n"
        f'- Nếu ngữ cảnh không đủ để trả lời, trả lời chính xác: "{REFUSAL_PHRASE}"\n'
        "- Không bịa thông tin ngoài ngữ cảnh. Trả lời bằng cùng ngôn ngữ của câu hỏi.\n\n"
        f"NGỮ CẢNH:\n{context_block}\n\n"
        f"CÂU HỎI: {question}\n\n"
        "TRẢ LỜI:"
    )


def _refusal_result(model: str, contexts: Sequence[RetrievedChunk]) -> GenerationResult:
    """Build the standard refusal result."""
    return GenerationResult(
        answer=REFUSAL_PHRASE,
        citations=[],
        refused=True,
        model=model,
        latency_ms=0.0,
        contexts=list(contexts),
    )


class MockGenerator:
    """Deterministic extractive generator for demos and unit tests.

    Answers with the first sentence of the best context plus its ``[S1]``
    citation; refuses when there is no evidence. Never touches the network.
    """

    @property
    def name(self) -> str:
        """Backend name reported in results."""
        return "mock"

    def generate(self, question: str, contexts: Sequence[RetrievedChunk]) -> GenerationResult:
        """Produce an extractive answer or a refusal.

        Args:
            question: User question (unused beyond validation).
            contexts: Retrieved chunks, best first.

        Returns:
            A :class:`~core.models.GenerationResult` with a valid ``[S1]``
            citation when contexts exist, otherwise the refusal phrase.

        Raises:
            GenerationError: If the question is blank.
        """
        if not question or not question.strip():
            raise GenerationError("Question must be a non-blank string")
        started = time.perf_counter()
        if not contexts:
            result = _refusal_result(self.name, contexts)
            return GenerationResult(
                answer=result.answer,
                citations=[],
                refused=True,
                model=self.name,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                contexts=list(contexts),
            )

        best_text = contexts[0].chunk.text.strip()
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(best_text) if s.strip()]
        summary = sentences[0] if sentences else best_text
        if len(summary) > 400:
            summary = summary[:397].rstrip() + "..."
        answer = f"{summary} [S1]"
        valid, dangling = validate_citations(answer, len(contexts))
        citations = [contexts[i - 1].chunk.chunk_id for i in valid]
        if dangling:  # pragma: no cover - mock never emits dangling marks
            logger.warning("MockGenerator produced dangling citations: %s", dangling)
        return GenerationResult(
            answer=answer,
            citations=citations,
            refused=False,
            model=self.name,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            contexts=list(contexts),
        )


class OllamaGenerator:
    """Local LLM generation through the Ollama HTTP API.

    Args:
        base_url: Ollama server base URL (default ``http://127.0.0.1:11434``).
        model: Ollama model tag (e.g. ``qwen2.5:1.5b-instruct``).
        timeout: Request timeout in seconds.

    Raises:
        GenerationError: If ``requests`` is unavailable.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:1.5b-instruct",
        *,
        timeout: float = 120.0,
    ) -> None:
        """Store connection settings and import requests lazily."""
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - requests is a hard dep
            raise GenerationError("requests is required for the Ollama backend") from exc
        self._requests = requests
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    @property
    def name(self) -> str:
        """Backend name reported in results."""
        return f"ollama:{self.model}"

    def generate(self, question: str, contexts: Sequence[RetrievedChunk]) -> GenerationResult:
        """Call Ollama ``/api/chat`` with the grounded prompt.

        Args:
            question: User question.
            contexts: Retrieved chunks, best first. Empty contexts short-
                circuit to a refusal without any network call.

        Returns:
            The generation result; ``refused`` is True when the model (or the
            empty-context path) produced the refusal phrase.

        Raises:
            GenerationError: On connection errors, non-200 responses, or an
                empty completion.
        """
        if not question or not question.strip():
            raise GenerationError("Question must be a non-blank string")
        if not contexts:
            return _refusal_result(self.name, contexts)

        prompt = build_prompt(question, contexts)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0},
        }
        started = time.perf_counter()
        try:
            response = self._requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
        except self._requests.exceptions.RequestException as exc:
            raise GenerationError(
                f"Cannot reach Ollama at {self.base_url}: {exc}. "
                "Is `ollama serve` running? Or set RAG_LLM_BACKEND=mock."
            ) from exc

        if response.status_code != 200:
            raise GenerationError(
                f"Ollama returned HTTP {response.status_code}: {response.text[:200]}"
            )
        try:
            data = response.json()
            answer = str(data["message"]["content"]).strip()
        except (ValueError, KeyError, TypeError) as exc:
            raise GenerationError(f"Unexpected Ollama response shape: {exc}") from exc
        if not answer:
            raise GenerationError("Ollama returned an empty completion")

        latency_ms = (time.perf_counter() - started) * 1000.0
        valid, dangling = validate_citations(answer, len(contexts))
        citations = [contexts[i - 1].chunk.chunk_id for i in valid]
        if dangling:
            logger.warning("Dangling citation marks in answer: %s", dangling)
        refused = REFUSAL_PHRASE in answer
        return GenerationResult(
            answer=answer,
            citations=[] if refused else citations,
            refused=refused,
            model=self.name,
            latency_ms=latency_ms,
            contexts=list(contexts),
        )
