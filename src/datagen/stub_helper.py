"""STUB helper for Day-1 skeleton detectors.

STUB: Replaced once real detectors in ``src/detectors/`` are implemented
(Spec Section 7). Stores and loads the planted pattern structure in
``data/.planted_stub.json`` without touching ``data/labels.csv``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import config

STUB_MANIFEST_PATH: Path = config.DATA_DIR / ".planted_stub.json"


def save_planted_stub(patterns: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Persist planted stub pattern metadata for Day-1 stub detectors."""
    target = path or STUB_MANIFEST_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(patterns, indent=2), encoding="utf-8")
    return target


def load_planted_stub(path: Path | None = None) -> list[dict[str, Any]]:
    """Load planted stub pattern metadata for Day-1 stub detectors."""
    target = path or STUB_MANIFEST_PATH
    if not target.exists():
        return []
    return json.loads(target.read_text(encoding="utf-8"))

