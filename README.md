# AntiLayer

> **Synthetic Data & Estimates Notice:** All accounts, transactions, and rupee figures in AntiLayer are synthetic or flow-based estimates. Risk flags are investigative leads for human analysts, never proof of guilt.

## 1. Overview

AntiLayer is a prototype transaction-network analytics system for synthetic UPI-style payments. It detects suspicious structures — circular rings, mule hubs, multi-hop layering chains, and structuring — while guarding against false alarms on busy merchants and salary accounts via peer-aware baselines. Unlike score-only tools, AntiLayer ranks cases by **Freeze Priority (estimated stoppable rupees)**, provides **Money Replay** to watch flows step by step, and emits **both-sides explanations** (why suspicious and why it could still be innocent).

---

## 2. Quick start

```bash
# 1. Create / activate Python 3.11+ environment and install dependencies
pip install -r requirements.txt

# 2. Generate synthetic UPI-style data (tiny Day-1 skeleton dataset: ~200 accounts, ~3,000 txns)
python -m src.datagen.generate --seed 42 --out data/

# 3. Run the end-to-end pipeline (graph build -> detectors -> scoring -> freeze -> evaluation)
python -m src.pipeline

# 4. Launch the 9-page analyst dashboard
streamlit run app/Home.py
```

On a fresh clone (for example Streamlit Community Cloud) the dashboard bootstraps
`data/` and runs `python -m src.pipeline` automatically on first load; this takes
about a minute. No manual steps are required.

Run the automated test suite before pushing any change:

```bash
pytest
```

*(Note: on Windows environments where pip `.exe` wrappers are restricted, run `python -m pytest` and `python -m streamlit run app/Home.py`.)*

---

## 3. Architecture diagram

```
data/accounts.csv, data/transactions.csv
        │
        ▼
src/graph_build.py  ──► G_multi (MultiDiGraph), G_agg (DiGraph), G_und (Graph)
        │
        ▼
src/detectors/      ──► cycles, passthrough, fan (mule_hub), paths, structuring,
(pluggable registry)    communities, propagation   ──► outputs/detections.json
        │
        ▼
src/peers.py        ──► per-account_type robust baselines & peer percentiles
        │
        ▼
src/scoring.py      ──► 0-100 score + Low/Med/High band + corroboration & guards
src/explain.py      ──► both-sides plain-English explanations (suspicious + innocent)
src/freeze.py       ──► retained_estimate, stoppable_value, freeze_priority
        │
        ▼
outputs/scores.csv, signals.csv, peers.csv, cases.csv
        │
        ├──► src/evaluate.py (ONLY reader of data/labels.csv) ──► outputs/metrics.json
        └──► app/Home.py + 8 Streamlit pages (Network Graph, Freeze Priority, Money Replay, ...)
```

---

## 4. Data

Schemas are **frozen** in `PROJECT_SPEC.md` Section 4 and `SPEC_ADDENDUM.md` Section A & D:

- **`data/accounts.csv`**: `account_id, account_type, created_date, bank, city, kyc_tier, avg_balance`
- **`data/transactions.csv`**: `txn_id, ts, src, dst, amount, channel, status`
- **`data/labels.csv`** *(ground truth; read ONLY by `src/evaluate.py` and `app/pages/6_Evaluation.py`)*: `account_id, is_fraud, pattern, group_id`
- **`data/fraud_flows.csv`** *(read ONLY by `src/evaluate.py` for stoppable-value-over-time ground truth)*: `txn_id, group_id, pattern, amount`

**Full synthetic dataset (`src/datagen/`):** Generates ~2,500 accounts (`2,501` at `SEED = 42`) and ~60,000 transactions (`59,889` at `SEED = 42`) over a 30-day window (`2026-11-15` to `2026-12-15`), including:
- **Fraud typologies:** 5 circular rings (`RING_01`..`RING_05`), 4 mule hubs (`HUB_01`..`HUB_04`), 6 layering chains (`CHAIN_01`..`CHAIN_06`, with fork-and-remerge and deliberate overlap between `HUB_01` and `CHAIN_01`), and 4 structuring cases (`STRUCT_01`..`STRUCT_04`), mixed with ~4% legitimate background noise transactions.
- **Hard negatives (`is_fraud = 0`):** busy merchants (240–560 unique payers, low pass-through), salary employers (fixed-date payroll fan-out), friend bill-splitting (small multi-day cycles), family transfers (repeated fixed-amount transfers), and large legitimate one-offs.

---

## 5. Detectors

All detectors implement `detect(G_multi, G_agg, accounts_df, txns_df, params) -> list[Detection]` in `src/detectors/` and auto-register via `src/detectors/base.py`, populating `evidence["first_flag_ts"]` for Money Replay.

- **Circular transactions (`cycles.py`):** Enumerates time- and amount-compatible simple cycles of length 3–6 (`cycle_max_enumerated = 5000`), verifies time-respecting traversal within `cycle_window_hours = 48` and amount similarity `cycle_amount_ratio = 0.80`, and filters out small flows (`< ₹1,000` per hop).
- **Pass-through / rapid movement (`passthrough.py`):** Computes FIFO inflow-to-outflow matching (`pass_ratio >= 0.85`, `dwell_minutes <= 60`, `min_inflow_events = 3`, `min_total_inflow = ₹10,000`), boosting new accounts (`< 30` days) and guarding low-forward merchants and salary employers.
- **Fan-in / fan-out / mule hub (`fan.py`):** Flags `>= 10` unique senders or recipients in `fan_window_hours = 24` combined with rapid pass-through (`mule_hub`), damped using peer percentiles within `account_type` for low-forward merchants and regular salary employers.
- **Multi-hop layering (`paths.py`):** Runs time-respecting DFS from source-like accounts up to `max_hops = 7` (`hop_window_minutes = 60`, per-hop retention `0.85–1.00`, cumulative retention `>= 0.60`, `min_path_hops = 4`) and deduplicates overlapping bursts/forks.
- **Structuring (`structuring.py`):** Groups outgoing transfers per source within `struct_window_hours = 48` for `>= 6` transactions in `[0.9 * ₹50,000, ₹50,000)` with low variance (`CV <= 0.15`) and optional second-leg consolidation.
- **Louvain communities (`communities.py`):** Runs `nx.community.louvain_communities` on `G_und` (`weight="total_amount"`, `seed=SEED`) and scores communities of size `3–60` (ignoring giant components) by internal-flow ratio, density, mean pass-through, and new-account share.
- **Risk propagation (`propagation.py`):** Iterative flow-weighted propagation from seeds (`>= 0.60`) with `prop_decay = 0.50`, `prop_max_hops = 2`, 5 iterations, `prop_cap = 0.30`, and merchant/salary guards.

---

## 6. Scoring and explanations

Weights live in `config.py` (Addendum Section E, summing to `1.00`):

| Signal | Weight |
|---|---|
| `cycle` | 0.18 |
| `passthrough` | 0.18 |
| `mule_hub` (fan) | 0.14 |
| `layering_path` | 0.14 |
| `structuring` | 0.08 |
| `community` | 0.08 |
| `propagation` | 0.10 |
| `peer_anomaly` | 0.10 |

- **Bands:** Low `0–34` (Green), Medium `35–69` (Amber), High `70–100` (Red).
- **Corroboration rule:** Accounts with at most one non-strong signal (`< 0.90`) are capped at `49` (Medium).
- **Legit dampeners:** Declared merchants with low pass-through and salary employers are damped by up to `40%`.
- **Both-sides explanations (`src/explain.py`):** Emits `explanation_suspicious` (numbers-backed lead), `explanation_innocent` (merchant/salary/peer check or explicit fallback), and joined `explanation`.
- **Freeze Priority (`src/freeze.py`):** Estimates `retained_estimate` over `retention_window_hours = 24`, `stoppable_value` (Med/High only), and `freeze_priority = (risk_score / 100) * stoppable_value`.

---

## 7. Evaluation results

> **Synthetic Data Notice:** Results below are computed by `src/evaluate.py` on the self-generated synthetic 2,501-account / 59,889-transaction dataset (`SEED = 42`). They are optimistic by construction and do not represent production accuracy.

| Metric | Value (High only) | Value (Medium+) |
|---|---|---|
| Precision | 1.0000 | 0.9160 |
| Recall | 0.5182 | 0.9909 |
| F1 | 0.6826 | 0.9520 |
| Ring/group-level recall (≥70% members) | — | 1.0000 (19/19 groups) |
| Busy-merchant FP rate | 0.0000 (0/4) | 0.0000 (0/4) |
| Salary-account FP rate | 0.0000 (0/15) | 0.0000 (0/15) |
| Bill-splitting / One-off FP rate | 0.0000 | 0.0000 |
| Family-transfer FP rate | 0.0000 (0/28) | 0.2500 (7/28) |
| Naive baseline F1 (`>15 txns/day` or `>₹50k`) | — | 0.3681 (P=0.2638, FP=187) |
| 3-seed robustness (`seeds 42, 43, 44` Med+ F1) | — | Mean 0.9578 (0.9437–0.9778) |

See [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) for the 3-minute live walkthrough and `docs/screenshots/` for dashboard captures.

---

## 8. Assumptions

- **Synthetic data & rupee estimates:** All accounts, transactions, balances, and stoppable rupee figures are estimates on synthetic data.
- **Investigative leads only:** Flags indicate patterns consistent with known typologies, never proof of fraud or guilt.
- **Known `account_type`:** KYC-declared `account_type` (`individual`, `merchant`, `salary_employer`, etc.) is assumed available for peer baselines (`src/peers.py`).
- **Illustrative structuring threshold:** `₹50,000` is an illustrative prototype threshold, not a legal or RBI reporting limit.
- **Successful transactions only:** Only `status == "success"` transactions are modelled; no device, IP, geolocation, or KYC-document signals exist.
- **Flow-inferred retention:** `retained_estimate` approximates plausible balance from inflow minus outflow over the trailing `retention_window_hours` (`24h`).
- **30-day window:** All timestamps are ISO strings in a single 30-day window (IST context).
- **Scoring & runtime notes:**
  - `score_normaliser` is set to `0.40` in `config.py` so accounts triggering 2–3 typologies (not all 8 signals simultaneously) reach the `70–100` High band.
  - `src/evaluate.py` uses `sklearn.metrics` with a pure-NumPy fallback if binary `.pyd` extensions are blocked by OS Application Control policies.

---

## 9. Limitations

- Self-generated synthetic ground truth yields optimistic metrics that do not represent production accuracy.
- Rule- and graph-based thresholds can be evaded by adaptive fraudsters splitting across thresholds or time windows.
- Exact cycle enumeration and multi-hop path search require streaming/sampling to scale to national UPI volumes.
- Cross-bank visibility is assumed; individual banks only observe their own legs of a transfer.
- No privacy engineering (pseudonymisation, RBAC, audit trails) is implemented in this prototype.

---

## 10. Future work

- Streaming ingestion and incremental graph maintenance.
- Learned scoring / Graph Neural Networks trained on real labelled bank/NPCI data.
- Inferring `account_type` dynamically from behaviour rather than relying solely on KYC declarations.
- Device, IP, and behavioural biometrics integration.
- Case management workflow, STR (Suspicious Transaction Report) export, and federated cross-bank detection.

---

## 11. Open-source credits

| Library | License | Link |
|---|---|---|
| NetworkX | BSD-3-Clause | https://networkx.org |
| pandas | BSD-3-Clause | https://pandas.pydata.org |
| NumPy | BSD-3-Clause | https://numpy.org |
| Streamlit | Apache-2.0 | https://streamlit.io |
| Plotly | MIT | https://plotly.com/python/ |
| PyVis | BSD-3-Clause | https://pyvis.readthedocs.io |
| scikit-learn | BSD-3-Clause | https://scikit-learn.org |
| pytest | MIT | https://docs.pytest.org |

---

## 12. Team and ownership

| # | Role | Owns |
|---|---|---|
| 1 | **Lead / integration / PPT** | Repo, `config.py`, interface contracts, merges, `README.md`, PPT, demo script, final submission |
| 2 | **Data engineer** | `src/datagen/*`, `src/graph_build.py`, data tests, hard negatives |
| 3 | **Detectors A (structural)** | `src/detectors/cycles.py`, `src/detectors/paths.py`, `src/detectors/communities.py` |
| 4 | **Detectors B (behavioural)** | `src/detectors/passthrough.py`, `src/detectors/fan.py`, `src/detectors/structuring.py`, `src/detectors/propagation.py` |
| 5 | **Scoring and evaluation** | `src/scoring.py`, `src/explain.py`, `src/evaluate.py`, `src/peers.py`, `app/pages/6_Evaluation.py`, tuning |
| 6 | **Dashboard** | `app/*`, `app/ui_helpers.py`, `src/freeze.py`, `src/replay.py`, graph visualisation, screenshots |

### How to contribute

1. Create a branch per feature named `feat/<area>-<name>` (e.g. `feat/detectors-cycles`, `feat/datagen-full`).
2. Open a pull request into `main` when ready.
3. Run `pytest` (or `python -m pytest`) and verify `streamlit run app/Home.py` before pushing.
4. Never edit another owner's files without telling them first. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the frozen contracts rule.

### License

Prototype created for TechFiesta 2026 (PS 4).

