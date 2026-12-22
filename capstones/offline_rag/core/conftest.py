"""Pytest bootstrap: make the ``core`` package importable from any CWD."""

from __future__ import annotations

import sys
from pathlib import Path

# core/ lives inside offline_rag/ — put offline_rag/ on sys.path so
# `import core.*` works regardless of where pytest is invoked from.
_OFFLINE_RAG_ROOT = Path(__file__).resolve().parent.parent
if str(_OFFLINE_RAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_OFFLINE_RAG_ROOT))
