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

