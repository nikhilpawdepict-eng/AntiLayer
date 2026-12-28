"""Inductive Graph-Feature ML Classifier for Hybrid Mule Detection.

Extracts account-level behavioural, graph-topology, and GraphSAGE-style
1-hop / 2-hop neighbourhood-aggregated features from ``G_agg``, ``accounts_df``,
``txns_df``, and ``peer_df``, then scores accounts using a RandomForest
classifier (with a pure-NumPy logistic regression fallback if sklearn binary
extensions are unavailable).

Strict zero-leakage guarantee:
- Never reads any evaluation ground-truth CSV files.
- Trains exclusively on separate, in-memory synthetic worlds generated with
  independent training seeds (default ``101, 102``).
"""

from __future__ import annotations

import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

import config
from src.datagen.fraud import inject_fraud_patterns
from src.datagen.legit import generate_legit_accounts, generate_legit_transactions
from src.graph_build import build_graphs
from src.peers import compute_peer_baselines

logger = logging.getLogger(__name__)

ML_FEATURE_NAMES: list[str] = [
    "unique_senders",
    "unique_recipients",
    "pass_ratio",
    "median_dwell_min",
    "txns_per_day",
    "avg_amount",
    "peer_deviation",
    "in_amount_log",
    "out_amount_log",
    "net_retention_ratio",
    "in_out_degree_ratio",
    "pagerank",
    "near_struct_count",
    "flow_velocity_score",
    "active_txns_log",
    "is_new_account",
    "kyc_is_min",
    "is_merchant",
    "is_salary_employer",
    "nbr1_mean_pass_ratio",
    "nbr1_max_pass_ratio",
    "nbr1_min_dwell_min",
    "nbr2_mean_pass_ratio",
]

_IN_MEMORY_MODEL_CACHE: dict[tuple[int, ...], dict[str, Any]] = {}


class _NumpyMLPClassifier:
    """Pure-NumPy 2-layer ReLU neural network fallback (non-linear interactions)."""

    def __init__(self, hidden: int = 24, lr: float = 0.08, steps: int = 320, l2: float = 1e-2) -> None:
        self.hidden = hidden
        self.lr = lr
        self.steps = steps
        self.l2 = l2
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.W1_: np.ndarray | None = None
        self.b1_: np.ndarray | None = None
        self.W2_: np.ndarray | None = None
        self.b2_: float = 0.0
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_NumpyMLPClassifier":
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.where(np.std(X, axis=0) > 1e-6, np.std(X, axis=0), 1.0)
        Xs = (X - self.mean_) / self.std_

        n, d = Xs.shape
        rng = np.random.default_rng(config.SEED)
        self.W1_ = rng.normal(0.0, np.sqrt(2.0 / max(d, 1)), size=(d, self.hidden))
        self.b1_ = np.zeros(self.hidden, dtype=float)
        self.W2_ = rng.normal(0.0, np.sqrt(1.0 / self.hidden), size=self.hidden)
        self.b2_ = 0.0

        pos = max(1.0, float(np.sum(y == 1)))
        neg = max(1.0, float(np.sum(y == 0)))
        sample_w = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))

        for _ in range(self.steps):
            z1 = Xs @ self.W1_ + self.b1_
            h1 = np.maximum(0.0, z1)
            logits = np.clip(h1 @ self.W2_ + self.b2_, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))

            err = (probs - y) * sample_w / n
            grad_W2 = h1.T @ err + self.l2 * self.W2_
            grad_b2 = float(np.sum(err))

            dh1 = np.outer(err, self.W2_)
            dz1 = dh1 * (z1 > 0.0)
            grad_W1 = Xs.T @ dz1 + self.l2 * self.W1_
            grad_b1 = np.sum(dz1, axis=0)

            self.W2_ -= self.lr * grad_W2
            self.b2_ -= self.lr * grad_b2
            self.W1_ -= self.lr * grad_W1
            self.b1_ -= self.lr * grad_b1

        # Input sensitivity importance across hidden layer weights
        sens = np.sum(np.abs(self.W1_) * np.abs(self.W2_)[None, :], axis=1)
        total = float(np.sum(sens))
        self.feature_importances_ = (sens / total) if total > 0 else np.full(d, 1.0 / max(d, 1))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        assert self.W1_ is not None and self.b1_ is not None and self.W2_ is not None
        Xs = (X - self.mean_) / self.std_
        h1 = np.maximum(0.0, Xs @ self.W1_ + self.b1_)
        logits = np.clip(h1 @ self.W2_ + self.b2_, -30.0, 30.0)
        p1 = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - p1, p1])


def extract_graph_features(
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    peer_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract 21 behavioural, graph-topology, and 1/2-hop neighbour features."""
    if accounts_df.empty:
        return pd.DataFrame(columns=["account_id", *ML_FEATURE_NAMES])

    peer_map = peer_df.set_index("account_id").to_dict("index") if not peer_df.empty else {}

    # Near-structuring outgoing count per source
    thresh = float(config.THRESHOLDS.get("struct_threshold", 50000.0))
    lower = float(config.THRESHOLDS.get("struct_lower_frac", 0.90)) * thresh
    near_counts: dict[str, int] = {}
    if txns_df is not None and not txns_df.empty:
        near_mask = (txns_df["amount"] >= lower) & (txns_df["amount"] < thresh)
        near_counts = txns_df.loc[near_mask].groupby("src")["txn_id"].count().to_dict()

    # Graph PageRank (fast power iteration)
    pr_map: dict[str, float] = {}
    if G_agg is not None and G_agg.number_of_nodes() > 0 and G_agg.number_of_edges() > 0:
        try:
            pr_map = nx.pagerank(G_agg, alpha=0.85, max_iter=50, weight="total_amount")
        except Exception:  # noqa: BLE001 - fallback to uniform
            n_nodes = max(1, G_agg.number_of_nodes())
            pr_map = {str(n): 1.0 / n_nodes for n in G_agg.nodes()}

    # Precompute 1-hop undirected neighbours and base pass/dwell lookup for GraphSAGE aggregation
    pass_lookup: dict[str, float] = {}
    dwell_lookup: dict[str, float] = {}
    for row in accounts_df.itertuples(index=False):
        aid = str(row.account_id)
        p_info = peer_map.get(aid, {})
        pass_lookup[aid] = float(p_info.get("pass_ratio", 0.0))
        dwell_lookup[aid] = float(p_info.get("median_dwell_min", 43200.0))

    nbrs1: dict[str, set[str]] = {}
    if G_agg is not None:
        for n in G_agg.nodes():
            sn = str(n)
            nbr_set = {str(v) for v in G_agg.successors(n)} | {str(u) for u in G_agg.predecessors(n)}
            nbr_set.discard(sn)
            nbrs1[sn] = nbr_set

    rows: list[dict[str, Any]] = []
    for row in accounts_df.itertuples(index=False):
        aid = str(row.account_id)
        acc_type = str(getattr(row, "account_type", "individual"))
        kyc_tier = str(getattr(row, "kyc_tier", "full"))
        p_info = peer_map.get(aid, {})

        ndata = G_agg.nodes[aid] if (G_agg is not None and aid in G_agg) else {}
        in_amt = float(ndata.get("in_amount", 0.0))
        out_amt = float(ndata.get("out_amount", 0.0))
        u_in = int(ndata.get("unique_in", 0))
        u_out = int(ndata.get("unique_out", 0))
        in_deg = int(ndata.get("in_deg", 0))
        out_deg = int(ndata.get("out_deg", 0))

        net_ret = max(0.0, in_amt - out_amt) / in_amt if in_amt > 0 else 0.0
        deg_ratio = (u_in + 1.0) / (u_out + 1.0)
        p_ratio = float(p_info.get("pass_ratio", 0.0))
        dwell_val = float(p_info.get("median_dwell_min", 43200.0))
        flow_vel = float(p_ratio * np.log1p(max(0.0, in_amt)) / max(dwell_val, 1.0))

        n1 = nbrs1.get(aid, set())
        if n1:
            n1_pass = [pass_lookup.get(x, 0.0) for x in n1]
            n1_dwell = [dwell_lookup.get(x, 43200.0) for x in n1]
            nbr1_mean_pass = float(np.mean(n1_pass))
            nbr1_max_pass = float(np.max(n1_pass))
            nbr1_min_dwell = float(np.min(n1_dwell))
        else:
            nbr1_mean_pass = 0.0
            nbr1_max_pass = 0.0
            nbr1_min_dwell = 43200.0

        n2: set[str] = set()
        for m in n1:
            n2.update(nbrs1.get(m, set()))
        n2.discard(aid)
        n2_diff = n2 - n1
        nbr2_mean_pass = (
            float(np.mean([pass_lookup.get(x, 0.0) for x in n2_diff])) if n2_diff else nbr1_mean_pass
        )

        rows.append(
            {
                "account_id": aid,
                "unique_senders": float(p_info.get("unique_senders", u_in)),
                "unique_recipients": float(p_info.get("unique_recipients", u_out)),
                "pass_ratio": float(p_info.get("pass_ratio", 0.0)),
                "median_dwell_min": float(p_info.get("median_dwell_min", 43200.0)),
                "txns_per_day": float(p_info.get("txns_per_day", 0.0)),
                "avg_amount": float(p_info.get("avg_amount", 0.0)),
                "peer_deviation": float(p_info.get("peer_deviation", 0.0)),
                "in_amount_log": float(np.log1p(max(0.0, in_amt))),
                "out_amount_log": float(np.log1p(max(0.0, out_amt))),
                "net_retention_ratio": round(net_ret, 4),
                "in_out_degree_ratio": round(deg_ratio, 4),
                "pagerank": float(pr_map.get(aid, 0.0)),
                "near_struct_count": float(near_counts.get(aid, 0)),
                "flow_velocity_score": round(flow_vel, 6),
                "active_txns_log": float(np.log1p(in_deg + out_deg)),
                "is_new_account": 1.0 if acc_type == "new_individual" else 0.0,
                "kyc_is_min": 1.0 if kyc_tier == "min" else 0.0,
                "is_merchant": 1.0 if acc_type == "merchant" else 0.0,
                "is_salary_employer": 1.0 if acc_type == "salary_employer" else 0.0,
                "nbr1_mean_pass_ratio": round(nbr1_mean_pass, 4),
                "nbr1_max_pass_ratio": round(nbr1_max_pass, 4),
                "nbr1_min_dwell_min": round(nbr1_min_dwell, 2),
                "nbr2_mean_pass_ratio": round(nbr2_mean_pass, 4),
            }
        )

    return pd.DataFrame(rows)


def _generate_training_world(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate one compact, isolated synthetic world purely for inductive ML training."""
    saved_cfg = dict(config.DATAGEN_CONFIG)
    try:
        config.DATAGEN_CONFIG.update(
            {
                "n_accounts": 750,
                "target_txns": 12000,
                "n_rings": 3,
                "n_mule_hubs": 3,
                "n_layering_chains": 4,
                "n_structuring": 3,
                "n_busy_merchants": 3,
                "n_salary_employers": 5,
                "salary_employees_per_employer": 15,
                "n_merchants": 35,
                "n_landlords": 12,
                "n_bill_split_groups": 5,
                "n_family_groups": 6,
                "n_large_oneoff": 6,
            }
        )
        rng = np.random.default_rng(seed)
        window_start = datetime.fromisoformat(str(config.DATAGEN_CONFIG["window_start_iso"]))
        window_days = int(config.DATAGEN_CONFIG["window_days"])

        legit_accs, hard_negs = generate_legit_accounts(
            rng=rng,
            n_total_accounts=680,
            window_start=window_start,
            window_days=window_days,
        )
        accounts_df = pd.DataFrame(legit_accs)
        legit_txns = generate_legit_transactions(
            rng=rng,
            accounts_df=accounts_df,
            hard_negatives=hard_negs,
            window_start=window_start,
            window_days=window_days,
            target_txns=11400,
        )
        accounts_df, fraud_txns, truth_map, _, _ = inject_fraud_patterns(
            rng=rng,
            accounts_df=accounts_df,
            window_start=window_start,
            window_days=window_days,
        )
        all_txns = legit_txns + fraud_txns
        txns_df = pd.DataFrame(all_txns)
        txns_df = txns_df[txns_df["src"] != txns_df["dst"]].sort_values("ts").reset_index(drop=True)
        txns_df.insert(0, "txn_id", [f"TRN{i + 1:06d}" for i in range(len(txns_df))])
        txns_df["ts_dt"] = pd.to_datetime(txns_df["ts"])

        _, G_agg, _ = build_graphs(accounts_df, txns_df)
        peer_df, _ = compute_peer_baselines(accounts_df, txns_df)
        feat_df = extract_graph_features(G_agg, accounts_df, txns_df, peer_df)

        y = np.array(
            [1 if aid in truth_map else 0 for aid in feat_df["account_id"].tolist()],
            dtype=int,
        )
        return feat_df, y
    finally:
        config.DATAGEN_CONFIG.clear()
        config.DATAGEN_CONFIG.update(saved_cfg)


def train_hybrid_classifier(
    train_seeds: tuple[int, ...] = (101, 102),
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Train inductive RandomForest (or pure-NumPy fallback) on separate seeds."""
    seed_key = tuple(int(s) for s in train_seeds)
    if seed_key in _IN_MEMORY_MODEL_CACHE:
        return _IN_MEMORY_MODEL_CACHE[seed_key]

    target_cache = cache_path or (config.OUTPUTS_DIR / "ml_model.pkl")
    if target_cache.exists():
        try:
            with target_cache.open("rb") as fh:
                bundle = pickle.load(fh)
            if (
                isinstance(bundle, dict)
                and bundle.get("feature_names") == ML_FEATURE_NAMES
                and tuple(bundle.get("train_seeds", ())) == seed_key
            ):
                _IN_MEMORY_MODEL_CACHE[seed_key] = bundle
                return bundle
        except Exception:  # noqa: BLE001 - retrain cleanly if cache unreadable
            pass

    feat_frames: list[pd.DataFrame] = []
    y_parts: list[np.ndarray] = []
    for s in seed_key:
        fdf, y_part = _generate_training_world(s)
        feat_frames.append(fdf)
        y_parts.append(y_part)

    X_df = pd.concat(feat_frames, ignore_index=True)
    X = X_df[ML_FEATURE_NAMES].to_numpy(dtype=float)
    y = np.concatenate(y_parts)

    model_kind = "RandomForestClassifier"
    try:
        from sklearn.ensemble import RandomForestClassifier

        clf: Any = RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=config.SEED,
            n_jobs=1,
        )
        clf.fit(X, y)
    except (ImportError, OSError):
        model_kind = "NumpyMLPClassifier"
        clf = _NumpyMLPClassifier().fit(X, y)

    importances = np.asarray(clf.feature_importances_, dtype=float)
    feat_imp = sorted(
        [
            {"feature": name, "importance": round(float(val), 4)}
            for name, val in zip(ML_FEATURE_NAMES, importances)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    bundle = {
        "model": clf,
        "model_kind": model_kind,
        "feature_names": list(ML_FEATURE_NAMES),
        "train_seeds": list(seed_key),
        "train_rows": int(len(X)),
        "train_positives": int(np.sum(y)),
        "feature_importances": feat_imp,
    }
    _IN_MEMORY_MODEL_CACHE[seed_key] = bundle

    try:
        target_cache.parent.mkdir(parents=True, exist_ok=True)
        with target_cache.open("wb") as fh:
            pickle.dump(bundle, fh)
    except OSError:
        logger.debug("Could not persist ML model cache to %s", target_cache)

    return bundle


def predict_ml_risk(
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    peer_df: pd.DataFrame,
    model_bundle: dict[str, Any] | None = None,
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """Predict inductive ML fraud probability in ``[0.0, 1.0]`` per account."""
    if accounts_df.empty:
        return pd.DataFrame(columns=["account_id", "ml_prob", "ml_risk_score", "ml_top_features"])

    bundle = model_bundle or train_hybrid_classifier(
        train_seeds=config.ML_TRAIN_SEEDS,
        cache_path=cache_path,
    )
    feat_df = extract_graph_features(G_agg, accounts_df, txns_df, peer_df)
    X = feat_df[ML_FEATURE_NAMES].to_numpy(dtype=float)

    clf = bundle["model"]
    probs = clf.predict_proba(X)[:, 1]
    top_feats = [f["feature"] for f in bundle.get("feature_importances", [])[:3]]
    top_str = ";".join(top_feats)

    return pd.DataFrame(
        {
            "account_id": feat_df["account_id"].tolist(),
            "ml_prob": [round(float(p), 4) for p in probs],
            "ml_risk_score": [int(round(100.0 * float(p))) for p in probs],
            "ml_top_features": [top_str] * len(feat_df),
        }
    )


def get_feature_importances(
    model_bundle: dict[str, Any] | None = None,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return sorted learned feature importances for dashboard & evaluation."""
    bundle = model_bundle or train_hybrid_classifier(cache_path=cache_path)
    return list(bundle.get("feature_importances", []))
