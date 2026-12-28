# AntiLayer — 3-Minute Hackathon Pitch & Live Demo Script

> **Notice:** All accounts, transactions, devices, and rupee values shown in AntiLayer are synthetic or flow-based estimates. Risk flags are investigative leads for human compliance officers, never proof of guilt.

## One-Sentence Pitch
*"Traditional bank rules check one transaction at a time, so money mules split and bounce funds across accounts in minutes. AntiLayer connects transfers and shared devices into a graph, combines Graph Pattern Detectors + an Inductive AI Classifier while protecting busy merchants and salary employers via Peer Baselines, and ranks who to freeze first in real time."*

---

## 0:00 – 0:45 | 1. Command Center & Live Transfer Guard (`app/Home.py`)
- Show the **4 Executive KPIs** (`2,501` accounts, `~60k` txns, `6` active stoppable cases, `₹11.77 L` stoppable now).
- Click the 3 **Live Pre-Settlement Transfer Check** presets right at the top:
  1. **Preset: Mule Syndicate Transfer** -> instantly returns **`BLOCK & ESCALATE`** with shared-device (`DEV_OP_xxx`) + active case evidence.
  2. **Preset: Structuring Burst** -> catches near-`₹50,000` split transfers.
  3. **Preset: Legit Retail Payment** -> returns **`ALLOW`** because the receiver is a verified merchant with low forwarding.
- Point out **Active Cases Ranked by Freeze Priority** and **Account Types & Guard Coverage** (`0%` false alarms on `merchant` and `salary_employer`).

## 0:45 – 1:35 | 2. Trace & Money Replay (`1_Trace_and_Replay.py`)
- Open **Trace and Replay** -> **Money Replay** tab.
- Select a case (e.g. `chain_0001` or `cycle_0001`) and press **Play** to watch rupees move hop by hop with the **First Alert Marker** showing the exact minute detection fired.
- Switch briefly to **Interactive Network Graph** or **Detected Typology Cases** (`Circular Rings`, `Layering Chains`, `Mule Hubs`, `Structuring`, `Shared Device Syndicates`).

## 1:35 – 2:25 | 3. Investigate & Freeze Simulator (`2_Investigate_and_Freeze.py`)
- Use the **Account Type Filter** (`merchant`, `salary_employer`, `individual`, `new_individual`) or click the 1-click compare buttons:
  - **Inspect Top Mule** vs. **Inspect Busy Merchant (`ACC00001`)** -> show how a 400-customer shop scores `Low` while a mule scores `High`, backed by **Why suspicious** + **Innocent-explanation check**.
- Click **Download STR Brief (.txt)** to show regulator-ready case export.
- Scroll to **Freeze Priority & What-If Simulation** and drag the freeze timestamp `t` slider to show **Prevented First-Hop Outflows** vs. **Downstream Exposure (Upper Bound)** and the With vs. Without Freeze curve.

## 2:25 – 3:00 | 4. Model Benchmarks & Live Tuning (`3_Model_and_Validation.py`)
- Open **Model and Validation** to answer technical judge questions:
  - **Naive Baseline vs. Graph Rules vs. Trained RandomForest ML (separate seeds `101, 102`, zero leakage) vs. AntiLayer Hybrid** (`F1 = 0.965` Med+, `0.953` High vs. `0.373` naive baseline).
  - **Hard-Negative False Positives** (`0%` on merchants, salary employers, and family transfers), **Rule-Detector Ablation**, and **Live Threshold Tuning**.
