#!/usr/bin/env python3
"""
Repository-wide validator for AIBook project.
Checks Python files, notebooks, HTML files, lesson structure, and more.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import subprocess
from pathlib import Path
from html.parser import HTMLParser
from typing import List, Tuple, Dict, Set

# Try to import yaml, provide fallback
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


class ValidationResult:
    def __init__(self):
        self.passed = []
        self.failed = []
        self.warnings = []
        self.skipped = []

    def add_pass(self, check_name: str, message: str = ""):
        self.passed.append((check_name, message))

    def add_fail(self, check_name: str, message: str):
        self.failed.append((check_name, message))

    def add_warning(self, check_name: str, message: str):
        self.warnings.append((check_name, message))

    def add_skip(self, check_name: str, message: str):
        self.skipped.append((check_name, message))

    def print_summary(self):
        print("\n" + "=" * 70)
        print("VALIDATION SUMMARY")
        print("=" * 70)

        if self.passed:
            print(f"\n[PASS] {len(self.passed)} checks passed:")
            for name, msg in self.passed:
                print(f"  ✓ {name}" + (f": {msg}" if msg else ""))

        if self.warnings:
            print(f"\n[WARNING] {len(self.warnings)} warnings:")
            for name, msg in self.warnings:
                print(f"  ⚠ {name}: {msg}")

        if self.skipped:
            print(f"\n[SKIP] {len(self.skipped)} checks skipped:")
            for name, msg in self.skipped:
                print(f"  - {name}: {msg}")

        if self.failed:
            print(f"\n[FAIL] {len(self.failed)} checks failed:")
            for name, msg in self.failed:
                print(f"  ✗ {name}: {msg}")

        print("\n" + "=" * 70)
        total = len(self.passed) + len(self.failed)
        print(f"Total: {len(self.passed)}/{total} passed")
        print("=" * 70)


def find_files(root: Path, pattern: str, exclude_dirs: List[str]) -> List[Path]:
    """Find files matching pattern, excluding specified directories."""
    files = []
    for path in root.rglob(pattern):
        if path.is_file():
            # Check if path contains any excluded directory
            skip = False
            for exclude in exclude_dirs:
                if exclude in path.parts:
                    skip = True
                    break
            if not skip:
                files.append(path)
    return files


def check_python_files(root: Path, result: ValidationResult):
    """Check 1: py_compile every *.py file."""
    import py_compile

    exclude_dirs = ['.venv', '.claude', '.lesson_build', '.playwright-mcp', '__pycache__']
    py_files = find_files(root, '*.py', exclude_dirs)

    failed_files = []
    for py_file in py_files:
        try:
            py_compile.compile(str(py_file), doraise=True)
        except py_compile.PyCompileError as e:
            failed_files.append(f"{py_file.relative_to(root)}: {e}")

    if failed_files:
        result.add_fail("Python syntax check", f"{len(failed_files)} files failed")
        for f in failed_files[:5]:  # Show first 5
            result.add_fail("  ", f)
        if len(failed_files) > 5:
            result.add_fail("  ", f"... and {len(failed_files) - 5} more")
    else:
        result.add_pass("Python syntax check", f"{len(py_files)} files OK")


def check_notebooks(root: Path, result: ValidationResult):
    """Check 2: JSON-parse every *.ipynb; flag cells missing 'id'."""
    exclude_dirs = ['.venv', '.claude', '.lesson_build', '.playwright-mcp', '__pycache__']
    nb_files = find_files(root, '*.ipynb', exclude_dirs)

    failed_files = []
    cells_without_id = []

    for nb_file in nb_files:
        try:
            with open(nb_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Check cells for 'id' field
            if 'cells' in data:
                for i, cell in enumerate(data['cells']):
                    if 'id' not in cell:
                        cells_without_id.append(f"{nb_file.relative_to(root)}: cell {i}")
        except json.JSONDecodeError as e:
            failed_files.append(f"{nb_file.relative_to(root)}: {e}")
        except Exception as e:
            failed_files.append(f"{nb_file.relative_to(root)}: {e}")

    if failed_files:
        result.add_fail("Notebook JSON parsing", f"{len(failed_files)} files failed")
        for f in failed_files:
            result.add_fail("  ", f)
    else:
        result.add_pass("Notebook JSON parsing", f"{len(nb_files)} files OK")

    if cells_without_id:
        result.add_warning("Notebook cell IDs", f"{len(cells_without_id)} cells missing 'id'")
        for c in cells_without_id[:5]:
            result.add_warning("  ", c)
        if len(cells_without_id) > 5:
            result.add_warning("  ", f"... and {len(cells_without_id) - 5} more")
    else:
        result.add_pass("Notebook cell IDs", "All cells have 'id'")


def check_html_scripts(root: Path, result: ValidationResult):
    """Check 3: Extract inline <script> bodies from interactive_lesson*.html → node --check."""
    # Check if node is available
    try:
        subprocess.run(['node', '--version'], capture_output=True, check=True)
        has_node = True
    except (subprocess.CalledProcessError, FileNotFoundError):
        has_node = False

    if not has_node:
        result.add_skip("HTML script syntax check", "node not available")
        return

    html_files = list(root.rglob('interactive_lesson*.html'))
    failed_files = []

    for html_file in html_files:
        try:
            with open(html_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Extract script tags with their attributes; only syntax-check
            # actual JavaScript (skip type="application/json", templates, etc.)
            scripts = re.findall(r'<script([^>]*)>(.*?)</script>', content, re.DOTALL)

            for i, (attrs, script) in enumerate(scripts):
                type_match = re.search(r'type\s*=\s*["\']([^"\']+)["\']', attrs)
                if type_match:
                    script_type = type_match.group(1).strip().lower()
                    if script_type not in ('text/javascript', 'application/javascript',
                                          'module', 'text/ecmascript', 'application/ecmascript'):
                        continue
                if script.strip():
                    # Write to temp file and check with node
                    with tempfile.NamedTemporaryFile(mode='w', suffix='.js', delete=False) as tmp:
                        tmp.write(script)
                        tmp_path = tmp.name

                    try:
                        proc = subprocess.run(
                            ['node', '--check', tmp_path],
                            capture_output=True,
                            text=True
                        )
                        if proc.returncode != 0:
                            failed_files.append(f"{html_file.relative_to(root)}: script {i}: {proc.stderr}")
                    finally:
                        os.unlink(tmp_path)
        except Exception as e:
            failed_files.append(f"{html_file.relative_to(root)}: {e}")

    if failed_files:
        result.add_fail("HTML script syntax check", f"{len(failed_files)} errors")
        for f in failed_files[:5]:
            result.add_fail("  ", f)
        if len(failed_files) > 5:
            result.add_fail("  ", f"... and {len(failed_files) - 5} more")
    else:
        result.add_pass("HTML script syntax check", f"{len(html_files)} files OK")


class HTMLBalanceChecker(HTMLParser):
    """Check HTML tag balance and collect IDs."""
    def __init__(self):
        super().__init__()
        self.tag_stack = []
        self.ids = []
        self.void_elements = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
                              'link', 'meta', 'param', 'source', 'track', 'wbr'}
        self.in_script = False
        self.in_style = False

    def handle_starttag(self, tag, attrs):
        if tag == 'script':
            self.in_script = True
        elif tag == 'style':
            self.in_style = True
        elif tag not in self.void_elements and not self.in_script and not self.in_style:
            self.tag_stack.append(tag)

        # Collect IDs
        for attr_name, attr_value in attrs:
            if attr_name == 'id' and attr_value:
                self.ids.append(attr_value)

    def handle_endtag(self, tag):
        if tag == 'script':
            self.in_script = False
        elif tag == 'style':
            self.in_style = False
        elif tag not in self.void_elements and not self.in_script and not self.in_style:
            if self.tag_stack and self.tag_stack[-1] == tag:
                self.tag_stack.pop()


def check_html_balance(root: Path, result: ValidationResult):
    """Check 4: HTML balance check + duplicate id detection."""
    html_files = list(root.rglob('interactive_lesson*.html'))
    failed_files = []
    duplicate_ids = []

    for html_file in html_files:
        try:
            with open(html_file, 'r', encoding='utf-8') as f:
                content = f.read()

            checker = HTMLBalanceChecker()
            checker.feed(content)

            # Check for unbalanced tags
            if checker.tag_stack:
                failed_files.append(f"{html_file.relative_to(root)}: unbalanced tags: {checker.tag_stack}")

            # Check for duplicate IDs
            id_counts = {}
            for id_val in checker.ids:
                id_counts[id_val] = id_counts.get(id_val, 0) + 1

            duplicates = [id_val for id_val, count in id_counts.items() if count > 1]
            if duplicates:
                duplicate_ids.append(f"{html_file.relative_to(root)}: {duplicates}")

        except Exception as e:
            failed_files.append(f"{html_file.relative_to(root)}: {e}")

    if failed_files:
        result.add_fail("HTML tag balance", f"{len(failed_files)} files with issues")
        for f in failed_files[:5]:
            result.add_fail("  ", f)
    else:
        result.add_pass("HTML tag balance", f"{len(html_files)} files OK")

    if duplicate_ids:
        result.add_fail("HTML duplicate IDs", f"{len(duplicate_ids)} files with duplicates")
        for d in duplicate_ids:
            result.add_fail("  ", d)
    else:
        result.add_pass("HTML duplicate IDs", "No duplicates found")


def check_lesson_structure(root: Path, result: ValidationResult):
    """Check 5: Lesson structure - 5 section ids, frame-row==4, details.soc==9, easybox==1."""
    html_files = list(root.rglob('interactive_lesson*.html'))
    issues = []

    for html_file in html_files:
        try:
            with open(html_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Check for the 5 lesson block section ids used by the template:
            # theory / implementation / experiment / engineering / assessment
            section_ids = ['theory', 'implementation', 'experiment', 'engineering', 'assessment']
            missing_sections = [s for s in section_ids if f'id="{s}"' not in content]
            if missing_sections:
                issues.append(f"{html_file.relative_to(root)}: missing sections: {missing_sections}")

            # Check frame-row count == 4
            frame_row_count = len(re.findall(r'class="[^"]*frame-row[^"]*"', content))
            if frame_row_count != 4:
                issues.append(f"{html_file.relative_to(root)}: frame-row count is {frame_row_count}, expected 4")

            # Check details.soc count == 9
            details_soc_count = len(re.findall(r'<details[^>]*class="[^"]*soc[^"]*"', content))
            if details_soc_count != 9:
                issues.append(f"{html_file.relative_to(root)}: details.soc count is {details_soc_count}, expected 9")

            # Check easybox count == 2 (template uses two easybox elements)
            easybox_count = len(re.findall(r'class="[^"]*easybox[^"]*"', content))
            if easybox_count != 2:
                issues.append(f"{html_file.relative_to(root)}: easybox count is {easybox_count}, expected 2")

        except Exception as e:
            issues.append(f"{html_file.relative_to(root)}: {e}")

    if issues:
        result.add_warning("Lesson structure", f"{len(issues)} issues found")
        for issue in issues[:5]:
            result.add_warning("  ", issue)
        if len(issues) > 5:
            result.add_warning("  ", f"... and {len(issues) - 5} more")
    else:
        result.add_pass("Lesson structure", f"{len(html_files)} files OK")


def check_local_links(root: Path, result: ValidationResult):
    """Check 6: Local <img src> and href targets exist."""
    html_files = list(root.rglob('*.html'))
    broken_links = []

    for html_file in html_files:
        try:
            with open(html_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Strip inline script/style bodies so JS string literals
            # (e.g. '<a href="'+esc(l.path)+'">') are not treated as HTML
            content = re.sub(r'<script\b[^>]*>.*?</script>', '', content, flags=re.DOTALL | re.IGNORECASE)
            content = re.sub(r'<style\b[^>]*>.*?</style>', '', content, flags=re.DOTALL | re.IGNORECASE)

            # Extract img src
            img_srcs = re.findall(r'<img[^>]+src="([^"]+)"', content)
            # Extract href
            hrefs = re.findall(r'<a[^>]+href="([^"]+)"', content)

            html_dir = html_file.parent

            # Check img src
            for src in img_srcs:
                if src.startswith(('http://', 'https://', 'data:', 'mailto:', '#')):
                    continue
                # Remove query string and fragment
                src_path = src.split('?')[0].split('#')[0]
                if src_path:
                    full_path = html_dir / src_path
                    if not full_path.exists():
                        broken_links.append(f"{html_file.relative_to(root)}: img src '{src}' not found")

            # Check href
            for href in hrefs:
                if href.startswith(('http://', 'https://', 'data:', 'mailto:', '#')):
                    continue
                # Remove query string and fragment
                href_path = href.split('?')[0].split('#')[0]
                if href_path:
                    full_path = html_dir / href_path
                    if not full_path.exists():
                        broken_links.append(f"{html_file.relative_to(root)}: href '{href}' not found")

        except Exception as e:
            broken_links.append(f"{html_file.relative_to(root)}: {e}")

    if broken_links:
        result.add_warning("Local links", f"{len(broken_links)} broken links")
        for link in broken_links[:5]:
            result.add_warning("  ", link)
        if len(broken_links) > 5:
            result.add_warning("  ", f"... and {len(broken_links) - 5} more")
    else:
        result.add_pass("Local links", "All local links valid")


def check_forbidden_content(root: Path, result: ValidationResult):
    """Check 7: Scan for CJK ranges, Turkish chars, placeholders, absolute paths."""
    exclude_dirs = ['.venv', '.claude', '.lesson_build', '.playwright-mcp', '__pycache__', 'tools']
    files_to_check = []
    files_to_check.extend(find_files(root, '*.py', exclude_dirs))
    files_to_check.extend(find_files(root, '*.html', exclude_dirs))

    issues = []

    # Patterns to check
    cjk_pattern = re.compile(r'[一-鿿㐀-䶿豈-﫿]')
    turkish_pattern = re.compile(r'[İĞğ]')
    placeholder_patterns = ['__LESSON_DATA__', 'PLACEHOLDER_JSON', '<!--CONTINUE-->']
    absolute_path_patterns = ['/' + 'home' + '/kronosss2002', '/' + 'mnt' + '/data']  # split to avoid self-flag

    for file_path in files_to_check:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            rel_path = file_path.relative_to(root)

            # Check CJK
            if cjk_pattern.search(content):
                issues.append(f"{rel_path}: contains CJK characters")

            # Check Turkish
            if turkish_pattern.search(content):
                issues.append(f"{rel_path}: contains Turkish characters (İĞğ)")

            # Check placeholders
            for placeholder in placeholder_patterns:
                if placeholder in content:
                    issues.append(f"{rel_path}: contains placeholder '{placeholder}'")

            # Check absolute paths
            for abs_path in absolute_path_patterns:
                if abs_path in content:
                    issues.append(f"{rel_path}: contains absolute path '{abs_path}'")

        except Exception as e:
            issues.append(f"{file_path.relative_to(root)}: {e}")

    if issues:
        result.add_warning("Forbidden content", f"{len(issues)} issues found")
        for issue in issues[:10]:
            result.add_warning("  ", issue)
        if len(issues) > 10:
            result.add_warning("  ", f"... and {len(issues) - 10} more")
    else:
        result.add_pass("Forbidden content", "No issues found")


def check_lesson_yaml(root: Path, result: ValidationResult):
    """Check 8: lesson.yaml exists for every interactive_lesson HTML folder."""
    html_files = list(root.rglob('interactive_lesson*.html'))
    missing_yaml = []
    invalid_yaml = []

    for html_file in html_files:
        html_dir = html_file.parent
        yaml_file = html_dir / 'lesson.yaml'

        if not yaml_file.exists():
            # Also check for lesson.yml
            yaml_file_alt = html_dir / 'lesson.yml'
            if not yaml_file_alt.exists():
                missing_yaml.append(f"{html_file.relative_to(root)}: no lesson.yaml/lesson.yml")
                continue
            else:
                yaml_file = yaml_file_alt

        # Try to parse YAML
        try:
            with open(yaml_file, 'r', encoding='utf-8') as f:
                if HAS_YAML:
                    yaml.safe_load(f)
                else:
                    # Fallback: just check if file is readable
                    content = f.read()
                    if not content.strip():
                        invalid_yaml.append(f"{yaml_file.relative_to(root)}: empty file")
        except Exception as e:
            invalid_yaml.append(f"{yaml_file.relative_to(root)}: {e}")

    if missing_yaml:
        result.add_warning("lesson.yaml existence", f"{len(missing_yaml)} missing")
        for m in missing_yaml[:5]:
            result.add_warning("  ", m)
        if len(missing_yaml) > 5:
            result.add_warning("  ", f"... and {len(missing_yaml) - 5} more")
    else:
        result.add_pass("lesson.yaml existence", "All found")

    if invalid_yaml:
        result.add_fail("lesson.yaml parsing", f"{len(invalid_yaml)} invalid")
        for i in invalid_yaml:
            result.add_fail("  ", i)
    else:
        if HAS_YAML:
            result.add_pass("lesson.yaml parsing", "All valid")
        else:
            result.add_skip("lesson.yaml parsing", "PyYAML not installed (files readable)")


def main():
    parser = argparse.ArgumentParser(description='Repository validator')
    parser.add_argument('--quick', action='store_true', help='Skip slow checks')
    parser.add_argument('--root', type=str, default='.', help='Root directory to validate')
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        print(f"Error: Root directory '{root}' does not exist")
        sys.exit(1)

    print(f"Validating repository at: {root}")
    if args.quick:
        print("Mode: QUICK (some checks may be limited)")
    print()

    result = ValidationResult()

    # Run all checks
    print("[1/8] Checking Python files...")
    check_python_files(root, result)

    print("[2/8] Checking Jupyter notebooks...")
    check_notebooks(root, result)

    print("[3/8] Checking HTML scripts...")
    check_html_scripts(root, result)

    print("[4/8] Checking HTML balance...")
    check_html_balance(root, result)

    print("[5/8] Checking lesson structure...")
    check_lesson_structure(root, result)

    print("[6/8] Checking local links...")
    check_local_links(root, result)

    print("[7/8] Checking for forbidden content...")
    check_forbidden_content(root, result)

    print("[8/8] Checking lesson.yaml files...")
    check_lesson_yaml(root, result)

    # Print summary
    result.print_summary()

    # Exit with error if any failures
    if result.failed:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == '__main__':
    main()
