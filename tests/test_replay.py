"""Tests for Money Replay frame builder (SPEC_ADDENDUM.md Section B)."""

from __future__ import annotations

import pandas as pd

from src.detectors.base import Detection
from src.replay import build_replay_frames


def test_replay_frames_count_and_last_frame_complete() -> None:
    """Frame count matches distinct timestamps and last frame contains all case txns."""
    det = Detection(
        detector="layering_path",
        accounts=["A", "B", "C", "D"],
        strength=0.9,
        group_id="CHAIN_T",
        evidence={"first_flag_ts": "2026-12-01T10:10:00"},
        txn_ids=["T1", "T2", "T3"],
    )
    txns_df = pd.DataFrame(
        [
            {"txn_id": "T1", "ts": "2026-12-01T10:00:00", "src": "A", "dst": "B", "amount": 10000.0, "channel": "IMPS"},
            {"txn_id": "T2", "ts": "2026-12-01T10:10:00", "src": "B", "dst": "C", "amount": 9500.0, "channel": "IMPS"},
            {"txn_id": "T3", "ts": "2026-12-01T10:20:00", "src": "C", "dst": "D", "amount": 9000.0, "channel": "IMPS"},
        ]
    )
    scores_df = pd.DataFrame(
        [{"account_id": a, "band": "High"} for a in ["A", "B", "C", "D"]]
    )

    replay = build_replay_frames("CHAIN_T", [det], txns_df, scores_df)
    assert len(replay["frames"]) == 3
    assert replay["frames"][-1]["txn_count"] == 3
    assert len(replay["frames"][-1]["edges"]) == 3
    assert replay["frames"][0]["alert_triggered"] is False
    assert replay["frames"][1]["alert_triggered"] is True


def test_replay_unknown_case_and_max_nodes_cap() -> None:
    """Unknown case returns empty frames safely and max_nodes caps node positions."""
    txns_df = pd.DataFrame(
        [{"txn_id": f"T{i}", "ts": f"2026-12-01T10:{i:02d}:00", "src": f"A{i}", "dst": f"A{i+1}", "amount": 1000.0, "channel": "UPI_P2P"} for i in range(10)]
    )
    det = Detection(
        detector="layering_path",
        accounts=[f"A{i}" for i in range(11)],
        strength=0.9,
        group_id="CHAIN_CAP",
        txn_ids=[f"T{i}" for i in range(10)],
    )
    empty_res = build_replay_frames("MISSING", [det], txns_df, pd.DataFrame())
    assert empty_res["frames"] == []

    capped = build_replay_frames("CHAIN_CAP", [det], txns_df, pd.DataFrame(), max_nodes=5)
    assert len(capped["positions"]) <= 5
