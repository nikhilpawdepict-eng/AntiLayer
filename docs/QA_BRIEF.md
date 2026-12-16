# AntiLayer — Judge Q&A Practice & Honesty Brief (Part 5)

> **Synthetic Data & Estimates Notice:** All accounts, transactions, balances, and rupee figures in AntiLayer are synthetic or flow-based estimates. Risk flags are investigative leads for human analysts, never proof of guilt.

---

## 1. Module Walkthroughs (Q&A Format)

### How `scoring.py` & `peers.py` Work
1. Every account starts with 6 behavioural features (unique senders, unique recipients, pass-through ratio, median dwell time, transactions/day, average amount) compared against accounts of its **own `account_type`** using median and IQR (`peers.py`).
2. Each of the 7 detectors emits normalised `[0.0, 1.0]` signal strengths (`cycle`, `passthrough`, `mule_hub`, `layering_path`, `structuring`, `community`) plus iterative flow-weighted `propagation` (`prop_cap = 0.30`).
3. `scoring.py` computes a weighted sum (`WEIGHTS` summing to `1.00`), scales it by `score_normaliser = 0.35`, and maps to **Low (0–34)**, **Medium (35–69)**, or **High (70–100)**.
4. A **corroboration rule** caps any account with at most one non-strong signal (`< 0.90`) at `49` (`Medium`), so single weak anomalies cannot trigger `High`.
5. **Legitimate dampeners** reduce scores by up to `40%` for declared `merchant` accounts with low onward forwarding (`< 0.30`) and `salary_employer` accounts.

**Worked example from `outputs/scores.csv` (`SEED = 42`):**
- `ACC02416` (overlapping mule-hub collector & layering chain `chain_0006`) triggers `layering_path: 1.00`, `mule_hub: 0.94`, `community: 0.48`, and `propagation: 0.30`. Weighted sum `= 0.14(1.00) + 0.14(0.94) + 0.08(0.48) + 0.10(0.30) = 0.340` (`+ peer_anomaly`), scaled by `0.35` -> **100/100 (High)**.
- By contrast, all 4 busy merchants (`HN_MERCH_01..04`, 240–560 payers each) and all 15 salary employers (`HN_SAL_01..15`) scored **Low** (`0%` false-positive rate).

**Hardest judge follow-up questions:**
- **Q: What if a fraudster opens a merchant-tagged account (`account_type = merchant`) to evade the dampener?**
  - *Answer:* The merchant guard only damps merchants whose onward forwarding ratio is below `merchant_forward_cap = 0.30`. If a merchant-tagged account rapidly forwards `>= 85%` of inflows within `60` minutes, the guard does not damp it, `passthrough` and `mule_hub` fire, and `peer_anomaly` flags it as an extreme outlier among `merchant` peers. Inferring `account_type` dynamically from behaviour is listed under Future Work.
- **Q: Why does a single strong detector cap at 49 unless strength >= 0.90?**
  - *Answer:* Real-world transaction graphs produce occasional coincidental anomalies (e.g., family transfers or large one-offs). Requiring two independent signals or `strength >= 0.90` keeps `High`-band precision at `1.0000` (`0` false positives in High on our 2,501-account test) while surfacing weaker single leads in `Medium` for human review.

---

### How `freeze.py` ("Money Still Stoppable") Works
1. Instead of ranking cases only by risk score, `freeze.py` asks: *how many rupees are plausibly still sitting in flagged accounts right now?*
2. For any evaluation timestamp `as_of`, `retained_estimate` computes `max(0, inflow - outflow)` over the trailing `retention_window_hours = 24`.
3. Only accounts in **Medium** or **High** get `stoppable_value = retained_estimate` (`0` for `Low`), and `freeze_priority = (risk_score / 100) * stoppable_value`.
4. Cases (`cycle`, `mule_hub`, `layering_path`, `structuring`) are ranked by total `case_stoppable_value`, telling analysts where intervention still matters.
5. Freezing account `X` at time `t` simulates two separate quantities: `prevented_first_hop` (direct outflows from `X` after `t`, conservative headline) and `downstream_exposure` (time-respecting reachable hops after `t`, strictly labelled as an upper bound).

**Worked example from `outputs/cases.csv` (`SEED = 42`):**
- Case `hub_0001` (`ACC02068;ACC02415;ACC02416;ACC02417`, strength `0.938`) has `case_stoppable_value = ₹149,747.83` and `case_freeze_priority = ₹103,024.11`, ranking **#1** above older completed rings (`cycle_0001..0005`) whose money already moved out (`₹0` stoppable in the trailing 24h), with `chain_0006` ranking **#2** (`₹92,382.60` stoppable, `ACC02416` holding `₹30,016.03`).

**Hardest judge follow-up questions:**
- **Q: You don't have real bank account balances — how can you claim rupees are stoppable?**
  - *Answer:* We explicitly label every figure as a **flow-inferred estimate** (`max(0, inflow - outflow)` over 24h), never a verified ledger balance. In production, a bank would swap `retained_estimate` for live available-balance APIs while keeping the exact same `freeze_priority` ranking and simulation logic.
- **Q: Why don't you add `prevented_first_hop` and `downstream_exposure` together?**
  - *Answer:* Adding them would double-count the same rupees as they hop from A -> B -> C. `prevented_first_hop` is the conservative headline metric, while `downstream_exposure` is displayed separately as an upper bound.

---

### How `cycles.py` & `paths.py` Scale Without Exploding
1. Before running `nx.simple_cycles(G_agg, length_bound=6)`, `cycles.py` prunes edges that lack both a time- and amount-compatible predecessor and successor in `G_multi`, then caps enumeration at `cycle_max_enumerated = 5000`.
2. Each candidate cycle is checked for a time-respecting traversal within `cycle_window_hours = 48` and hop amount similarity `>= 0.80`, filtering out small `< ₹1,000`/hop flows (such as friend bill-splitting).
3. `paths.py` starts time-respecting DFS only from source-like accounts (or upstream origins) up to `max_hops = 7` using binary search (`bisect_left`) over sorted timestamps within `hop_window_minutes = 60`.
4. Per-hop retention `[0.85, 1.00]` and cumulative retention `>= 0.60` prune background traffic immediately, and overlapping bursts/forks are merged by `>= 0.60` node overlap.
5. On the `2,501`-account / `59,889`-transaction graph, all 7 detectors + scoring + evaluation complete in ~25 seconds (and live slider re-runs in `13.26s`).

**Hardest judge follow-up questions:**
- **Q: `nx.simple_cycles` is exponential in the worst case — how would this work at national UPI scale?**
  - *Answer:* In production you cannot enumerate global cycles on hundreds of millions of accounts. You would maintain incremental sliding-window edge indices (e.g., Kafka/Flink), prune edges outside `[0.85, 1.00]` velocity/retention ratios, and run bounded-depth local neighbourhood searches triggered only on rapid pass-through nodes.
- **Q: Why do you evaluate on self-generated synthetic data?**
  - *Answer:* Real UPI transaction graphs cannot be shared publicly due to privacy and RBI/NPCI regulations. We make our synthetic dataset honest by injecting 5 realistic hard-negative cohorts (40 bill-splitting accounts, 28 family accounts, 24 one-offs, 15 salary employers, 4 busy merchants) and reporting per-cohort false-positive rates (`25%` Med+ FP on family transfers, `0%` on busy merchants and salary employers) alongside a naive rule baseline (`F1 = 0.3681` vs AntiLayer `0.9520`).

---

## 2. Honesty Check Summary (Audit Results)
Every numeric estimate and synthetic metric across the dashboard and [README.md](file:///c:/Users/pawde/Desktop/AntiLayer/README.md) has been audited:
- **Home (`app/Home.py`):** Top Synthetic Data Notice banner, `"Total stoppable value (estimate)"`, `"Suspicious Value Over Time (Estimate)"`, and `"stoppable_value (est.)"` / `"freeze_priority (est.)"` column headers.
- **Suspicious Accounts (`2_Suspicious_Accounts.py`):** Page caption states synthetic data, flow-based estimates, and investigative leads; columns labelled `(est.)`.
- **Account Investigation (`3_Account_Investigation.py`):** Page caption states synthetic data, estimates, and investigative leads; `"Stoppable (est.)"` and `"Freeze Priority (est.)"` KPIs.
- **Rings & Chains (`4_Rings_and_Chains.py`):** Caption states synthetic data; `"Total Flow (est.)"` and `"Stoppable Value (est.)"`.
- **Threshold Sliders (`5_Threshold_Sliders.py`):** Caption states synthetic data; `"Stoppable Value (est.)"`.
- **Evaluation (`6_Evaluation.py`):** Prominent `st.warning` banner (`"Synthetic data; results are optimistic and are not production accuracy."`), `"Stoppable Fraud Value Across as_of Times (Estimate)"`, `"INR (Synthetic Estimate)"`.
- **Freeze Priority (`7_Freeze_Priority.py`):** Caption states synthetic flow-based estimates; tables and metrics labelled `(est.)`; explicit note never to add `prevented_first_hop` and `downstream_exposure`.
- **Money Replay (`8_Money_Replay.py`):** Caption states synthetic data; `"₹ Moved So Far (est.)"` and `"Cumulative ₹ Moved (est.)"`.
