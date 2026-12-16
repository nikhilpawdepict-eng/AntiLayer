"""Detector plugins package (Spec Section 7)."""

from src.detectors.base import (
    DETECTOR_REGISTRY,
    Detection,
    discover_detectors,
    get_detector,
    get_registered_detectors,
    register_detector,
    run_all_detectors,
)

__all__ = [
    "DETECTOR_REGISTRY",
    "Detection",
    "discover_detectors",
    "get_detector",
    "get_registered_detectors",
    "register_detector",
    "run_all_detectors",
]

