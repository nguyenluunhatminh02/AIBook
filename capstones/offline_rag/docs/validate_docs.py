"""Docs completeness checker for the Offline RAG Assistant documentation set.

Validates that every required documentation file exists, is non-empty, and
contains the sections that operators rely on during incidents. Exits non-zero
so it can gate CI before a demo or release.

Usage:
    python docs/validate_docs.py              # human-readable report
    python docs/validate_docs.py --json       # machine-readable report
    python docs/validate_docs.py --docs-dir PATH

Exit codes:
    0  all checks passed
    1  one or more checks failed
    2  docs directory not found / not a directory
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

# --------------------------------------------------------------------------
# Contract: required files and the sections each must contain.
# Changing this contract is a docs-API change — update tests alongside it.
# --------------------------------------------------------------------------

DEFAULT_DOCS_DIR: Final[Path] = Path(__file__).resolve().parent

README_SECTIONS: Final[tuple[str, ...]] = (
    "Architecture",
    "Setup",
    "Configuration",
    "Quickstart",
)

API_REQUIRED_PATHS: Final[tuple[str, ...]] = (
    "/health",
    "/ingest",
    "/search",
    "/ask",
)

RUNBOOK_REQUIRED_SECTIONS: Final[tuple[str, ...]] = ("Recovery",)

POSTMORTEM_SECTIONS: Final[tuple[str, ...]] = (
    "Summary",
    "Impact",
    "Timeline",
    "Root cause",
    "Action items",
)


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single documentation check.

    Attributes:
        name: Stable identifier of the check (e.g. ``file_exists``).
        target: Path or heading the check applied to, relative to docs dir.
        passed: Whether the check succeeded.
        message: Human-readable detail; empty string when passed.
    """

    name: str
    target: str
    passed: bool
    message: str = ""


@dataclass
class ValidationReport:
    """Aggregated result of a full docs validation run.

    Attributes:
        docs_dir: Directory that was validated.
        results: Individual check results in execution order.
    """

    docs_dir: str
    results: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Return True when every check passed."""
        return all(r.passed for r in self.results)

    @property
    def failures(self) -> list[CheckResult]:
        """Return only the failed checks."""
        return [r for r in self.results if not r.passed]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the report."""
        return {
            "docs_dir": self.docs_dir,
            "passed": self.passed,
            "total": len(self.results),
            "failed": len(self.failures),
            "results": [asdict(r) for r in self.results],
        }


def _read(path: Path) -> str:
    """Read a UTF-8 text file, tolerating decode errors.

    Args:
        path: File to read.

    Returns:
        File contents as str; empty string if unreadable.
    """
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def check_file_exists(docs_dir: Path, filename: str) -> CheckResult:
    """Assert that a required doc file exists and is non-empty.

    Args:
        docs_dir: Documentation root directory.
        filename: Required file name relative to ``docs_dir``.

    Returns:
        CheckResult with ``name="file_exists"``.
    """
    path = docs_dir / filename
    if not path.is_file():
        return CheckResult("file_exists", filename, False, "file missing")
    if path.stat().st_size == 0:
        return CheckResult("file_exists", filename, False, "file is empty")
    return CheckResult("file_exists", filename, True)


def check_sections(
    docs_dir: Path,
    filename: str,
    sections: tuple[str, ...],
) -> list[CheckResult]:
    """Assert that a doc contains required section headings.

    Args:
        docs_dir: Documentation root directory.
        filename: Document to inspect.
        sections: Section names to look for (case-insensitive substring).

    Returns:
        One CheckResult per section, plus a ``file_exists`` failure result
        if the file itself is absent.
    """
    path = docs_dir / filename
    if not path.is_file():
        return [CheckResult("file_exists", filename, False, "file missing")]

    text = _read(path).lower()
    results: list[CheckResult] = []
    for section in sections:
        found = section.lower() in text
        results.append(
            CheckResult(
                name="section",
                target=f"{filename}#{section}",
                passed=found,
                message="" if found else "section heading not found",
            )
        )
    return results


def check_api_paths(docs_dir: Path, filename: str = "API.md") -> list[CheckResult]:
    """Assert that every required HTTP route is documented.

    Args:
        docs_dir: Documentation root directory.
        filename: API reference document.

    Returns:
        One CheckResult per required route path.
    """
    path = docs_dir / filename
    if not path.is_file():
        return [CheckResult("file_exists", filename, False, "file missing")]

    text = _read(path)
    results: list[CheckResult] = []
    for route in API_REQUIRED_PATHS:
        pattern = re.escape(route)
        found = bool(re.search(pattern, text))
        results.append(
            CheckResult(
                name="api_route",
                target=f"{filename}:{route}",
                passed=found,
                message="" if found else "route not documented",
            )
        )
    return results


def check_mermaid_diagram(docs_dir: Path, filename: str = "README.md") -> CheckResult:
    """Assert that the README contains a Mermaid architecture diagram.

    Args:
        docs_dir: Documentation root directory.
        filename: Document expected to hold the diagram.

    Returns:
        CheckResult with ``name="mermaid_diagram"``.
    """
    path = docs_dir / filename
    if not path.is_file():
        return CheckResult("file_exists", filename, False, "file missing")
    text = _read(path)
    found = "```mermaid" in text
    return CheckResult(
        name="mermaid_diagram",
        target=f"{filename}#mermaid",
        passed=found,
        message="" if found else "no ```mermaid block found",
    )


def check_runbook_troubleshooting(docs_dir: Path) -> CheckResult:
    """Assert the runbook documents troubleshooting content.

    Accepts either a "Troubleshooting" or a "Common issues" heading so the
    runbook may be organised with either phrasing.

    Args:
        docs_dir: Documentation root directory.

    Returns:
        CheckResult with ``name="section"``.
    """
    path = docs_dir / "RUNBOOK.md"
    if not path.is_file():
        return CheckResult("file_exists", "RUNBOOK.md", False, "file missing")
    text = _read(path).lower()
    found = "troubleshooting" in text or "common issues" in text
    return CheckResult(
        name="section",
        target="RUNBOOK.md#Troubleshooting",
        passed=found,
        message="" if found else "no troubleshooting/common-issues section",
    )


def check_internal_links(docs_dir: Path) -> list[CheckResult]:
    """Assert that relative ``.md`` links inside docs resolve to real files.

    External links (``http``/``https``) and same-file anchors are skipped.

    Args:
        docs_dir: Documentation root directory.

    Returns:
        One CheckResult per internal link found.
    """
    results: list[CheckResult] = []
    for src in ("README.md", "API.md", "RUNBOOK.md", "POSTMORTEM_TEMPLATE.md"):
        path = docs_dir / src
        if not path.is_file():
            continue
        text = _read(path)
        for match in re.finditer(r"\]\(([^)#]+\.md)(?:#[^)]*)?\)", text):
            target = match.group(1)
            if target.startswith(("http://", "https://")):
                continue
            resolved = (docs_dir / target).resolve()
            ok = resolved.is_file()
            results.append(
                CheckResult(
                    name="internal_link",
                    target=f"{src} -> {target}",
                    passed=ok,
                    message="" if ok else "linked file does not exist",
                )
            )
    return results


def validate_docs(docs_dir: Path | str = DEFAULT_DOCS_DIR) -> ValidationReport:
    """Run the full documentation validation contract.

    Args:
        docs_dir: Directory containing the documentation set.

    Returns:
        ValidationReport with one result per check.

    Raises:
        ValueError: If ``docs_dir`` does not exist or is not a directory.
    """
    root = Path(docs_dir)
    if not root.is_dir():
        raise ValueError(f"docs directory not found: {root}")

    report = ValidationReport(docs_dir=str(root))

    # 1. Required files.
    for filename in ("README.md", "API.md", "RUNBOOK.md", "POSTMORTEM_TEMPLATE.md"):
        report.results.append(check_file_exists(root, filename))

    # 2. README sections + architecture diagram.
    report.results.extend(check_sections(root, "README.md", README_SECTIONS))
    report.results.append(check_mermaid_diagram(root))

    # 3. API routes.
    report.results.extend(check_api_paths(root))

    # 4. Runbook troubleshooting + recovery sections.
    report.results.append(check_runbook_troubleshooting(root))
    report.results.extend(check_sections(root, "RUNBOOK.md", RUNBOOK_REQUIRED_SECTIONS))

    # 5. Postmortem template sections.
    report.results.extend(
        check_sections(root, "POSTMORTEM_TEMPLATE.md", POSTMORTEM_SECTIONS)
    )

    # 6. Cross-links between docs must resolve to files that exist.
    report.results.extend(check_internal_links(root))

    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument vector (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code: 0 pass, 1 failures found, 2 bad docs dir.
    """
    parser = argparse.ArgumentParser(
        description="Validate the Offline RAG Assistant documentation set."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DEFAULT_DOCS_DIR,
        help="Directory containing the docs (default: script directory).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a machine-readable JSON report on stdout.",
    )
    args = parser.parse_args(argv)

    try:
        report = validate_docs(args.docs_dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"Docs validation: {report.docs_dir}")
        for result in report.results:
            mark = "PASS" if result.passed else "FAIL"
            suffix = f" — {result.message}" if result.message else ""
            print(f"  [{mark}] {result.name}: {result.target}{suffix}")
        print(
            f"\n{'OK' if report.passed else 'FAILED'}: "
            f"{len(report.results) - len(report.failures)}/"
            f"{len(report.results)} checks passed"
        )

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
