"""Unit tests for the docs completeness checker (validate_docs).

Run with:
    pytest docs/tests -q

These tests exercise both the checker against the real documentation set
(integration) and its failure paths against synthetic fixtures (unit).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

DOCS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS_DIR))

import validate_docs as vd

# ---------------------------------------------------------------------------
# Integration: the real docs set must satisfy the full contract.
# ---------------------------------------------------------------------------


def test_real_docs_set_is_complete() -> None:
    """The shipped documentation set must pass every validation check."""
    report = vd.validate_docs(DOCS_DIR)
    assert report.passed, "docs validation failed:\n" + "\n".join(
        f"  - {f.target}: {f.message}" for f in report.failures
    )
    assert len(report.results) > 10  # sanity: contract is non-trivial


def test_real_docs_report_is_json_serializable() -> None:
    """to_dict() must round-trip through JSON for CI consumption."""
    import json

    report = vd.validate_docs(DOCS_DIR)
    payload = json.dumps(report.to_dict())
    assert '"passed": true' in payload


# ---------------------------------------------------------------------------
# Unit: individual checks on synthetic fixtures.
# ---------------------------------------------------------------------------


@pytest.fixture()
def empty_docs(tmp_path: Path) -> Path:
    """Return an empty directory acting as a docs root."""
    return tmp_path


def test_check_file_exists_missing(empty_docs: Path) -> None:
    """A missing file must fail with a 'file missing' message."""
    result = vd.check_file_exists(empty_docs, "README.md")
    assert not result.passed
    assert result.message == "file missing"


def test_check_file_exists_empty_file(empty_docs: Path) -> None:
    """A zero-byte file must fail with an 'empty' message."""
    (empty_docs / "README.md").write_text("", encoding="utf-8")
    result = vd.check_file_exists(empty_docs, "README.md")
    assert not result.passed
    assert "empty" in result.message


def test_check_file_exists_ok(empty_docs: Path) -> None:
    """A non-empty file must pass."""
    (empty_docs / "README.md").write_text("# hi\n", encoding="utf-8")
    result = vd.check_file_exists(empty_docs, "README.md")
    assert result.passed
    assert result.message == ""


def test_check_sections_case_insensitive(empty_docs: Path) -> None:
    """Section lookup must be case-insensitive substring matching."""
    (empty_docs / "API.md").write_text("## LATENCY SLOS\ntext\n", encoding="utf-8")
    results = vd.check_sections(empty_docs, "API.md", ("latency slos",))
    assert len(results) == 1
    assert results[0].passed


def test_check_sections_missing_heading(empty_docs: Path) -> None:
    """A required heading that is absent must fail."""
    (empty_docs / "API.md").write_text("no headings here\n", encoding="utf-8")
    results = vd.check_sections(empty_docs, "API.md", ("Recovery",))
    assert not results[0].passed
    assert results[0].message == "section heading not found"


def test_check_sections_missing_file(empty_docs: Path) -> None:
    """A missing document must yield a single file_exists failure."""
    results = vd.check_sections(empty_docs, "NOPE.md", ("Summary",))
    assert len(results) == 1
    assert results[0].name == "file_exists"


def test_check_api_paths_all_routes(empty_docs: Path) -> None:
    """Every required route must appear in the API doc."""
    content = "\n".join(f"## {r}" for r in vd.API_REQUIRED_PATHS)
    (empty_docs / "API.md").write_text(content, encoding="utf-8")
    results = vd.check_api_paths(empty_docs)
    assert len(results) == len(vd.API_REQUIRED_PATHS)
    assert all(r.passed for r in results)


def test_check_api_paths_detects_missing_route(empty_docs: Path) -> None:
    """An API doc missing /ask must fail exactly that route check."""
    (empty_docs / "API.md").write_text(
        "GET /health\nPOST /ingest\nPOST /search\n", encoding="utf-8"
    )
    results = vd.check_api_paths(empty_docs)
    failed = [r for r in results if not r.passed]
    assert len(failed) == 1
    assert "/ask" in failed[0].target


def test_check_mermaid_diagram_present(empty_docs: Path) -> None:
    """A README containing a mermaid fence must pass."""
    (empty_docs / "README.md").write_text(
        "# t\n```mermaid\nflowchart TB\n```\n", encoding="utf-8"
    )
    assert vd.check_mermaid_diagram(empty_docs).passed


def test_check_mermaid_diagram_absent(empty_docs: Path) -> None:
    """A README without a mermaid fence must fail."""
    (empty_docs / "README.md").write_text("# t\nno diagram\n", encoding="utf-8")
    assert not vd.check_mermaid_diagram(empty_docs).passed


def test_check_runbook_troubleshooting_synonyms(empty_docs: Path) -> None:
    """Either 'Troubleshooting' or 'Common issues' satisfies the check."""
    (empty_docs / "RUNBOOK.md").write_text("## Common issues\n", encoding="utf-8")
    assert vd.check_runbook_troubleshooting(empty_docs).passed

    (empty_docs / "RUNBOOK.md").write_text("## Troubleshooting\n", encoding="utf-8")
    assert vd.check_runbook_troubleshooting(empty_docs).passed

    (empty_docs / "RUNBOOK.md").write_text("nothing relevant\n", encoding="utf-8")
    assert not vd.check_runbook_troubleshooting(empty_docs).passed


def test_check_internal_links_resolves_and_flags(tmp_path: Path) -> None:
    """Relative links must resolve; dangling links must fail."""
    (tmp_path / "README.md").write_text(
        "[ok](API.md) [bad](MISSING.md) [ext](https://example.com/x.md)\n",
        encoding="utf-8",
    )
    (tmp_path / "API.md").write_text("# api\n", encoding="utf-8")

    results = vd.check_internal_links(tmp_path)
    assert len(results) == 2  # external link skipped
    by_target = {r.target: r.passed for r in results}
    assert by_target["README.md -> API.md"] is True
    assert by_target["README.md -> MISSING.md"] is False


# ---------------------------------------------------------------------------
# Unit: aggregate report behaviour.
# ---------------------------------------------------------------------------


def test_validate_docs_raises_on_missing_dir(tmp_path: Path) -> None:
    """A non-existent docs dir must raise ValueError."""
    with pytest.raises(ValueError, match="not found"):
        vd.validate_docs(tmp_path / "does-not-exist")


def test_validate_docs_flags_missing_files(empty_docs: Path) -> None:
    """An empty docs dir must fail file checks and report failures."""
    report = vd.validate_docs(empty_docs)
    assert not report.passed
    assert len(report.failures) >= 4
    assert all(f.name == "file_exists" for f in report.failures)


def test_report_failures_subset_of_results() -> None:
    """failures must be exactly the not-passed subset of results."""
    results = [
        vd.CheckResult("a", "x", True),
        vd.CheckResult("b", "y", False, "boom"),
        vd.CheckResult("c", "z", False, "bang"),
    ]
    report = vd.ValidationReport(docs_dir="/tmp", results=results)
    assert len(report.failures) == 2
    assert {f.target for f in report.failures} == {"y", "z"}


def test_main_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """CLI must return 0 on real docs, 1 on empty dir, 2 on missing dir."""
    # Real docs -> 0
    assert vd.main(["--docs-dir", str(DOCS_DIR)]) == 0

    # Empty dir -> 1
    empty = tmp_path / "empty"
    empty.mkdir()
    assert vd.main(["--docs-dir", str(empty)]) == 1

    # Missing dir -> 2
    assert vd.main(["--docs-dir", str(tmp_path / "nope")]) == 2

    out = capsys.readouterr().out
    assert "Docs validation" in out or out  # output produced


def test_main_json_output(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """--json must emit parseable JSON with expected keys."""
    import json

    empty = tmp_path / "empty"
    empty.mkdir()
    vd.main(["--docs-dir", str(empty), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["failed"] >= 4
    assert payload["total"] == len(payload["results"])
