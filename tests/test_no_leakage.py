"""Label-leakage guard test (Spec Section 4.3, Rule 2)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_labels_reference_in_detectors_or_scoring() -> None:
    """Detectors, scoring, graph_build, explain, peers, freeze, and replay must never reference 'labels'."""
    protected_files = list((REPO_ROOT / "src" / "detectors").glob("*.py")) + [
        REPO_ROOT / "src" / "graph_build.py",
        REPO_ROOT / "src" / "scoring.py",
        REPO_ROOT / "src" / "explain.py",
        REPO_ROOT / "src" / "peers.py",
        REPO_ROOT / "src" / "freeze.py",
        REPO_ROOT / "src" / "replay.py",
        REPO_ROOT / "src" / "live_check.py",
    ]
    offenders: list[str] = []
    for path in protected_files:
        text = path.read_text(encoding="utf-8").lower()
        if "labels" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))

    assert not offenders, f"Found forbidden 'labels' reference in: {offenders}"
