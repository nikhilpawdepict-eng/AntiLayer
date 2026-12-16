"""Base Detection data contract and pluggable detector registry.

Implements Spec Section 4.4 (Detection dataclass) and provides automatic module
discovery so new detectors can be added simply by dropping a file into
``src/detectors/``.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import pkgutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)

DetectorFn = Callable[
    [nx.MultiDiGraph, nx.DiGraph, pd.DataFrame, pd.DataFrame, dict[str, Any]],
    list["Detection"],
]


@dataclass
class Detection:
    """Single detection emitted by a detector module (Spec Section 4.4).

    Attributes:
        detector: Detector name, e.g. ``cycle``, ``passthrough``, ``fan_in``,
            ``fan_out``, ``mule_hub``, ``layering_path``, ``structuring``, ``community``.
        accounts: Account IDs involved in this detection.
        strength: Normalised suspicion strength in ``[0.0, 1.0]``.
        group_id: Stable group/case identifier, e.g. ``cycle_0007``.
        evidence: Detector-specific facts (amounts, times, counts, path,
            and optional ``first_flag_ts`` for Money Replay).
        txn_ids: Supporting transaction IDs for investigation and replay.
    """

    detector: str
    accounts: list[str]
    strength: float
    group_id: str
    evidence: dict[str, Any] = field(default_factory=dict)
    txn_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this Detection to a JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Detection":
        """Reconstruct a Detection instance from a dictionary."""
        return cls(
            detector=str(payload["detector"]),
            accounts=list(payload.get("accounts", [])),
            strength=float(payload["strength"]),
            group_id=str(payload["group_id"]),
            evidence=dict(payload.get("evidence", {})),
            txn_ids=list(payload.get("txn_ids", [])),
        )


DETECTOR_REGISTRY: dict[str, DetectorFn] = {}


def register_detector(name: str) -> Callable[[DetectorFn], DetectorFn]:
    """Decorator to register a detector function under ``name``."""

    def decorator(fn: DetectorFn) -> DetectorFn:
        DETECTOR_REGISTRY[name] = fn
        return fn

    return decorator


def discover_detectors(package_dir: Path | None = None) -> dict[str, DetectorFn]:
    """Import all detector modules in ``src/detectors/`` and register them.

    Any module exposing a ``@register_detector(...)`` function or a top-level
    ``detect(G_multi, G_agg, accounts_df, txns_df, params)`` function is
    automatically registered.
    """
    is_default = package_dir is None
    target_dir = Path(__file__).resolve().parent if package_dir is None else package_dir

    for module_info in pkgutil.iter_modules([str(target_dir)]):
        mod_name = module_info.name
        if mod_name.startswith("_") or mod_name == "base":
            continue
        if is_default:
            module = importlib.import_module(f"src.detectors.{mod_name}")
        else:
            file_path = target_dir / f"{mod_name}.py"
            spec = importlib.util.spec_from_file_location(f"_custom_detector_{mod_name}", file_path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        reg_name = getattr(module, "DETECTOR_NAME", mod_name)
        if hasattr(module, "detect") and reg_name not in DETECTOR_REGISTRY:
            DETECTOR_REGISTRY[reg_name] = getattr(module, "detect")

    return dict(DETECTOR_REGISTRY)


def get_registered_detectors() -> dict[str, DetectorFn]:
    """Return all discovered detectors, running discovery if empty."""
    if not DETECTOR_REGISTRY:
        discover_detectors()
    return dict(DETECTOR_REGISTRY)


def get_detector(name: str) -> DetectorFn:
    """Look up a registered detector by name."""
    detectors = get_registered_detectors()
    if name not in detectors:
        raise KeyError(f"Unknown detector '{name}'. Available: {sorted(detectors)}")
    return detectors[name]


def run_all_detectors(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Execute all registered detectors and return combined Detection objects."""
    detectors = discover_detectors()
    all_detections: list[Detection] = []
    for name, detect_fn in sorted(detectors.items()):
        try:
            found = detect_fn(G_multi, G_agg, accounts_df, txns_df, params)
            all_detections.extend(found)
            logger.info("Detector '%s' emitted %d detections", name, len(found))
        except Exception:
            logger.exception("Detector '%s' failed", name)
            raise
    return all_detections
