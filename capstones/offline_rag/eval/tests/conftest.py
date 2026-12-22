"""Pytest path bootstrap for the eval package tests.

Ensures the parent directory of ``eval/`` is on ``sys.path`` so tests can
``import eval`` regardless of how pytest is invoked.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PACKAGE_PARENT = str(Path(__file__).resolve().parents[2])
if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)
