"""Golden QA dataset loading and validation.

The golden dataset is the single source of truth for correctness scoring.
Pairs are frozen as JSON so every metric number is reproducible.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_TYPES = frozenset({"in", "hybrid", "ooc"})
VALID_LANGS = frozenset({"en", "vi"})


class GoldenDatasetError(ValueError):
    """Raised when the golden dataset file is missing or malformed."""


@dataclass(frozen=True)
class GoldenPair:
    """A single annotated question-answer pair.

    Attributes:
        id: Stable identifier, e.g. ``gq001``.
        question: The question text.
        type: ``in`` (fully answerable from corpus), ``hybrid`` (needs
            multiple chunks), or ``ooc`` (out-of-corpus, must refuse).
        lang: Language code, ``en`` or ``vi``.
        gold_keywords: Keywords the answer must contain (consumed as the
            correctness rubric). Empty for refusal pairs.
        min_keywords: Minimum number of gold keywords required for
            correctness. Defaults to ``max(1, ceil(len(gold_keywords) * 0.6))``
            when omitted.
        required_citations: Citation labels (e.g. ``S1``) the answer must
            contain. Empty for refusal pairs.
        expected_refusal: Whether the system must refuse the question.
        refusal_markers: Phrases that count as a refusal (used when
            ``expected_refusal`` is true).
        reference_answer: Optional human reference answer (documentation /
            offline sanity checks only; never used as a metric input).
    """

    id: str
    question: str
    type: str
    lang: str
    gold_keywords: tuple[str, ...] = ()
    min_keywords: int = 1
    required_citations: tuple[str, ...] = ()
    expected_refusal: bool = False
    refusal_markers: tuple[str, ...] = (
        "Không có đủ dữ liệu",
        "không có đủ dữ liệu",
        "insufficient information",
        "cannot find",
        "no information",
        "không tìm thấy",
    )
    reference_answer: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], index: int) -> GoldenPair:
        """Construct and validate a pair from a raw JSON mapping.

        Args:
            raw: Mapping loaded from the golden dataset file.
            index: Zero-based position in the file, used in error messages.

        Returns:
            A validated :class:`GoldenPair`.

        Raises:
            GoldenDatasetError: If required fields are missing or values are
                outside their allowed domain.
        """
        ctx = f"pair at index {index}"
        pair_id = raw.get("id")
        if not isinstance(pair_id, str) or not pair_id.strip():
            raise GoldenDatasetError(f"{ctx}: missing or empty 'id'")
        ctx = f"pair {pair_id!r}"

        question = raw.get("question")
        if not isinstance(question, str) or not question.strip():
            raise GoldenDatasetError(f"{ctx}: missing or empty 'question'")

        pair_type = raw.get("type")
        if pair_type not in VALID_TYPES:
            raise GoldenDatasetError(
                f"{ctx}: 'type' must be one of {sorted(VALID_TYPES)}, got {pair_type!r}"
            )

        lang = raw.get("lang")
        if lang not in VALID_LANGS:
            raise GoldenDatasetError(
                f"{ctx}: 'lang' must be one of {sorted(VALID_LANGS)}, got {lang!r}"
            )

        gold_keywords = _str_tuple(raw.get("gold_keywords", []), ctx, "gold_keywords")
        required_citations = _str_tuple(
            raw.get("required_citations", []), ctx, "required_citations"
        )
        refusal_markers = _str_tuple(
            raw.get("refusal_markers", cls.refusal_markers),
            ctx,
            "refusal_markers",
        )

        expected_refusal = raw.get("expected_refusal", False)
        if not isinstance(expected_refusal, bool):
            raise GoldenDatasetError(f"{ctx}: 'expected_refusal' must be a bool")

        min_keywords_raw = raw.get("min_keywords")
        if min_keywords_raw is None:
            min_keywords = max(1, -(-len(gold_keywords) * 6 // 10))  # ceil(0.6 * n)
        elif isinstance(min_keywords_raw, int) and not isinstance(
            min_keywords_raw, bool
        ):
            min_keywords = min_keywords_raw
        else:
            raise GoldenDatasetError(f"{ctx}: 'min_keywords' must be an int")

        if min_keywords < 0:
            raise GoldenDatasetError(f"{ctx}: 'min_keywords' must be >= 0")
        if not expected_refusal and not gold_keywords and not required_citations:
            raise GoldenDatasetError(
                f"{ctx}: non-refusal pair needs gold_keywords or required_citations"
            )
        if expected_refusal and gold_keywords:
            raise GoldenDatasetError(
                f"{ctx}: refusal pair must not declare gold_keywords"
            )

        reference_answer = raw.get("reference_answer", "")
        if not isinstance(reference_answer, str):
            raise GoldenDatasetError(f"{ctx}: 'reference_answer' must be a string")

        return cls(
            id=pair_id,
            question=question.strip(),
            type=pair_type,
            lang=lang,
            gold_keywords=gold_keywords,
            min_keywords=min_keywords,
            required_citations=required_citations,
            expected_refusal=expected_refusal,
            refusal_markers=refusal_markers,
            reference_answer=reference_answer.strip(),
        )

    @property
    def requires_citation(self) -> bool:
        """Whether a correct answer must include at least one citation."""
        return bool(self.required_citations)


def _str_tuple(value: Any, ctx: str, field_name: str) -> tuple[str, ...]:
    """Validate that ``value`` is a list/tuple of non-empty strings."""
    if not isinstance(value, (list, tuple)):
        raise GoldenDatasetError(f"{ctx}: '{field_name}' must be a list of strings")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise GoldenDatasetError(
                f"{ctx}: '{field_name}' entries must be non-empty strings"
            )
        out.append(item.strip())
    return tuple(out)


@dataclass(frozen=True)
class GoldenDataset:
    """An immutable collection of golden pairs with integrity metadata.

    Attributes:
        pairs: All pairs in file order.
        source_path: Where the dataset was loaded from.
    """

    pairs: tuple[GoldenPair, ...] = field(default_factory=tuple)
    source_path: Path | None = None

    def __len__(self) -> int:
        return len(self.pairs)

    def __iter__(self) -> Iterable[GoldenPair]:
        return iter(self.pairs)

    def by_id(self, pair_id: str) -> GoldenPair:
        """Look up a pair by id.

        Args:
            pair_id: The pair identifier.

        Returns:
            The matching pair.

        Raises:
            KeyError: If no pair has that id.
        """
        for pair in self.pairs:
            if pair.id == pair_id:
                return pair
        raise KeyError(f"no golden pair with id {pair_id!r}")

    @property
    def by_type(self) -> dict[str, list[GoldenPair]]:
        """Pairs grouped by ``type`` (in / hybrid / ooc)."""
        groups: dict[str, list[GoldenPair]] = {"in": [], "hybrid": [], "ooc": []}
        for pair in self.pairs:
            groups[pair.type].append(pair)
        return groups

    @property
    def by_lang(self) -> dict[str, list[GoldenPair]]:
        """Pairs grouped by language code."""
        groups: dict[str, list[GoldenPair]] = {"en": [], "vi": []}
        for pair in self.pairs:
            groups[pair.lang].append(pair)
        return groups

    @property
    def min_pair_count(self) -> int:
        """Required minimum number of pairs (capstone gate: 50+)."""
        return 50


def load_golden_dataset(
    path: Path | str | None = None,
    *,
    enforce_minimum: bool = True,
) -> GoldenDataset:
    """Load and validate the golden QA dataset from JSON.

    Args:
        path: Dataset path. Defaults to ``eval/data/golden_qa.json``.
        enforce_minimum: When true, require at least 50 pairs (capstone gate).

    Returns:
        A validated :class:`GoldenDataset`.

    Raises:
        GoldenDatasetError: If the file is missing, not valid JSON, contains
            duplicate ids, malformed pairs, or fewer than 50 pairs while
            ``enforce_minimum`` is true.
    """
    from eval.config import DEFAULT_GOLDEN_PATH

    resolved = Path(path) if path is not None else DEFAULT_GOLDEN_PATH
    if not resolved.is_file():
        raise GoldenDatasetError(f"golden dataset not found: {resolved}")

    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GoldenDatasetError(
            f"golden dataset {resolved} is not valid JSON: {exc}"
        ) from exc

    if isinstance(raw, dict):
        items = raw.get("pairs")
        if items is None:
            raise GoldenDatasetError(
                f"golden dataset {resolved}: top-level object must contain 'pairs'"
            )
    elif isinstance(raw, list):
        items = raw
    else:
        raise GoldenDatasetError(
            f"golden dataset {resolved}: expected object or list at top level"
        )

    if not isinstance(items, list):
        raise GoldenDatasetError(f"golden dataset {resolved}: 'pairs' must be a list")

    pairs: list[GoldenPair] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise GoldenDatasetError(f"pair at index {index}: must be a JSON object")
        pair = GoldenPair.from_dict(item, index)
        if pair.id in seen_ids:
            raise GoldenDatasetError(f"duplicate pair id {pair.id!r}")
        seen_ids.add(pair.id)
        pairs.append(pair)

    if enforce_minimum and len(pairs) < GoldenDataset().min_pair_count:
        raise GoldenDatasetError(
            f"golden dataset {resolved} has {len(pairs)} pairs; "
            f"need at least {GoldenDataset().min_pair_count}"
        )

    return GoldenDataset(pairs=tuple(pairs), source_path=resolved)
