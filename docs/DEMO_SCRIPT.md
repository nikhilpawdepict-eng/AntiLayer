# AntiLayer — 3-Minute Live Demo Script

> **Notice:** All accounts, transactions, and rupee values shown in AntiLayer are synthetic or flow-based estimates. Risk flags are investigative leads for human analysts, never proof of guilt.

## 0:00 – 0:30 | 1. Home Overview (`app/Home.py`)
- Open the dashboard (`streamlit run app/Home.py`) on **Overview**.
- Point out the top KPI strip: **~2,500 accounts**, **~60,000 transactions**, **19 detected cases** (5 rings, 6 chains, 4 hubs, 4 structuring bursts), and **"Total stoppable value (estimate)"** — rupees plausibly still retained in Medium/High accounts over the last 24h window.
- Briefly show the **Risk Score Distribution** histogram (Green Low / Amber Medium / Red High) and **Flagged Accounts per Detector**.

## 0:30 – 1:15 | 2. Money Replay of a Layering Chain (`8_Money_Replay.py`)
- Navigate to **8. Money Replay**.
- Select a layering chain (e.g., `chain_0001`).
- Press **▶ Play** (or scrub the step slider) to show rupees moving hop-by-hop in real time with amount labels and node bands lighting up.
- Point out the **First Alert Marker** vertical red dashed line and running counters (**₹ Moved So Far**, **Accounts Touched**, **Time Since First Hop**): *"We don't just flag after the fact — we show judges the exact moment the detector first triggered and how much moved after."*

## 1:15 – 2:00 | 3. Freeze Priority Simulation (`7_Freeze_Priority.py`)
- Navigate to **7. Freeze Priority**.
- Show **Cases Ranked by Stoppable Value** and the **Recommended Freeze Order** table (`freeze_priority = risk_score/100 * stoppable_value`).
- Scroll to the **Freeze Simulation** panel: pick an intermediate hub/chain account and move the freeze timestamp slider `t`.
- Highlight the two separate metrics:
  - **Prevented First-Hop Outflows** (conservative headline number), and
  - **Downstream Exposure** (explicitly labelled as an upper bound where the same money may be counted at several hops — never added together).
- Point out the **Cumulative Case Outflow With vs Without Freeze** chart.

## 2:00 – 2:35 | 4. Account Investigation & Peer Baseline (`3_Account_Investigation.py`)
- Navigate to **3. Account Investigation** and select a flagged mule hub (or a busy merchant hard negative for contrast).
- Show the **Risk Gauge**, the **Both-Sides Explanation** (**Why suspicious** with exact counts/rupees/minutes, and **Innocent-explanation check**), and the **Peer Baseline Percentiles** table (*"99th percentile among individuals vs typical among declared merchants"*).

## 2:35 – 3:00 | 5. Honest Evaluation & Live Threshold Sliders (`6_Evaluation.py` & `5_Threshold_Sliders.py`)
- Navigate to **6. Evaluation**: point out the prominent synthetic-data disclaimer, **Precision/Recall/F1** vs the naive baseline, **Ring-level recall**, **Hard-Negative False Positive Breakdown** (busy merchants, salary employers, bill-splitting, family transfers, large one-offs), **Detector Ablation**, and the **Stoppable Fraud Value Across `as_of` Times** curve.
- *(Optional if time permits)* Open **5. Threshold Sliders** and show live re-scoring in under 15 seconds.
