"""Central configuration for AntiLayer.

All tunable parameters, weights, thresholds, band cutoffs, paths, and
synthetic generator constants live here (Spec Section 2, 8; Addendum A, E).
"""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
DOCS_DIR: Path = BASE_DIR / "docs"

# Global determinism seed
SEED: int = 42

# Separate synthetic seeds used strictly to train the inductive ML classifier (never evaluated on)
ML_TRAIN_SEEDS: tuple[int, ...] = (101, 102)

# Scoring weights from SPEC_ADDENDUM.md Section E (must sum to 1.00)
WEIGHTS: dict[str, float] = {
    "cycle": 0.18,
    "passthrough": 0.18,
    "mule_hub": 0.14,
    "layering_path": 0.14,
    "structuring": 0.08,
    "community": 0.08,
    "propagation": 0.10,
    "peer_anomaly": 0.10,
}

# Risk band cutoffs (Spec Section 8)
BAND_CUTOFFS: dict[str, tuple[int, int]] = {
    "Low": (0, 34),
    "Medium": (35, 69),
    "High": (70, 100),
}

BAND_COLORS: dict[str, str] = {
    "Low": "#16A34A",     # Green
    "Medium": "#D97706",  # Amber
    "High": "#DC2626",    # Red
}

# Detector & feature thresholds (Spec Section 7, 8; Addendum Section A, C)
THRESHOLDS: dict[str, float | int] = {
    # Circular transactions (Spec 7.1)
    "cycle_window_hours": 48,
    "cycle_amount_ratio": 0.80,
    "cycle_min_length": 3,
    "cycle_max_length": 6,
    "cycle_min_amount": 1000.0,
    "cycle_max_enumerated": 5000,
    # Pass-through / rapid movement (Spec 7.2)
    "dwell_minutes": 60,
    "pass_ratio": 0.85,
    "min_inflow_events": 3,
    "min_total_inflow": 10000.0,
    "new_account_days": 30,
    # Fan-in / fan-out / mule hub (Spec 7.3)
    "fan_window_hours": 24,
    "fan_in_min": 10,
    "fan_out_min": 10,
    "merchant_forward_cap": 0.30,
    "merchant_damping_factor": 0.20,
    # Multi-hop layering paths (Spec 7.4)
    "max_hops": 7,
    "min_path_hops": 4,
    "hop_window_minutes": 60,
    "hop_retention_min": 0.85,
    "hop_retention_max": 1.00,
    "cum_retention_min": 0.60,
    # Structuring / smurfing (Spec 7.5)
    "struct_threshold": 50000.0,
    "struct_lower_frac": 0.90,
    "struct_min_txns": 6,
    "struct_window_hours": 48,
    # Louvain communities (Spec 7.6)
    "comm_min_size": 3,
    "comm_max_size": 60,
    # Risk propagation (Spec 7.7)
    "seed_threshold": 0.60,
    "prop_decay": 0.50,
    "prop_max_hops": 2,
    "prop_iterations": 5,
    "prop_cap": 0.30,
    # Scoring corroboration & dampeners (Spec 8)
    "score_normaliser": 0.35,
    "ml_blend_weight": 0.20,
    "ml_surface_prob_threshold": 0.75,
    "corroboration_cap": 49,
    "corroboration_strong_threshold": 0.90,
    "corroboration_weak_cutoff": 0.60,
    "corroboration_signal_min": 0.25,
    "top_signal_display_min": 0.05,
    "legit_dampener_max": 0.40,
    # Freeze Priority (Addendum A)
    "retention_window_hours": 24,
    # Peer baseline (Addendum C)
    "peer_z_clip": 3.0,
    "peer_anomaly_threshold": 0.60,
    # UI / Replay caps
    "graph_max_nodes": 300,
    "replay_max_nodes": 60,
    "ring_recall_member_threshold": 0.70,
}

# Synthetic data generator config (Spec Section 5: ~2,500 accounts, ~60,000 txns)
DATAGEN_CONFIG: dict[str, int | float | str] = {
    "n_accounts": 2500,
    "target_txns": 60000,
    "window_days": 30,
    "window_start_iso": "2026-11-15T00:00:00",
    "n_rings": 5,
    "n_mule_hubs": 4,
    "n_layering_chains": 6,
    "n_structuring": 4,
    "n_busy_merchants": 4,
    "n_salary_employers": 15,
    "salary_employees_per_employer": 20,
    "n_merchants": 120,
    "n_landlords": 40,
    "n_bill_split_groups": 10,
    "n_family_groups": 12,
    "n_large_oneoff": 12,
    "ring_size": 4,
    "ring_laps": 3,
    "mule_hub_senders": 24,
    "mule_hub_collectors": 2,
    "layering_chain_length": 5,
    "fraud_noise_ratio": 0.04,
}

# Categorical domains for synthetic data (Spec Section 4.1, 4.2)
ACCOUNT_TYPES: list[str] = [
    "individual",
    "merchant",
    "salary_employer",
    "salary_employee",
    "landlord",
    "new_individual",
]

BANKS: list[str] = [
    "HDFC_SIM",
    "SBI_SIM",
    "ICICI_SIM",
    "AXIS_SIM",
    "KOTAK_SIM",
    "YES_SIM",
]

CITIES: list[str] = [
    "Mumbai",
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Pune",
    "Chennai",
    "Kolkata",
    "Ahmedabad",
    "Jaipur",
    "Kochi",
]

CHANNELS: list[str] = ["UPI_P2P", "UPI_P2M", "IMPS", "NEFT"]

KYC_TIERS: list[str] = ["full", "min"]

# Baseline evaluation thresholds (Spec Section 10)
BASELINE_THRESHOLDS: dict[str, float | int] = {
    "txns_per_day": 15,
    "single_txn_amount": 50000.0,
}
