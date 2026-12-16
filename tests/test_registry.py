"""Tests for Detection dataclass and pluggable detector registry (Spec Section 4.4)."""

from __future__ import annotations

from src.detectors.base import (
    DETECTOR_REGISTRY,
    Detection,
    discover_detectors,
    get_detector,
)


def test_detection_roundtrip() -> None:
    """Detection serializes to dict and reconstructs identically."""
    det = Detection(
        detector="cycle",
        accounts=["ACC00001", "ACC00002", "ACC00003"],
        strength=0.85,
        group_id="RING_01",
        evidence={"laps": 3, "first_flag_ts": "2026-12-10T10:00:00"},
        txn_ids=["TXN000001", "TXN000002"],
    )
    restored = Detection.from_dict(det.to_dict())
    assert restored == det


def test_registry_discovers_builtin_detectors() -> None:
    """Registry discovers all detector modules in src/detectors/."""
    discovered = discover_detectors()
    for expected in ("cycle", "passthrough", "mule_hub", "layering_path", "structuring", "community"):
        assert expected in discovered
        assert callable(get_detector(expected))


def test_registry_auto_discovers_dropped_detector_file(tmp_path) -> None:
    """Dropping a file with ``detect()`` registers it when discovered."""
    (tmp_path / "custom_probe.py").write_text(
        "DETECTOR_NAME = 'custom_probe'\n"
        "def detect(G_multi, G_agg, accounts_df, txns_df, params):\n"
        "    return []\n",
        encoding="utf-8",
    )

    try:
        discovered = discover_detectors(package_dir=tmp_path)
        assert "custom_probe" in discovered
        assert callable(discovered["custom_probe"])
    finally:
        DETECTOR_REGISTRY.pop("custom_probe", None)
