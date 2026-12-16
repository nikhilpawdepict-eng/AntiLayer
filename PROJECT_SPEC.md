# PROJECT_SPEC.md: Suspicious Transaction Network Detection (TechFiesta, PS 4)

> Read this file fully before writing any code. It is the single source of truth. If something is ambiguous, pick the simplest option that satisfies the acceptance criteria, note the choice in `README.md` under "Assumptions", and move on.

---

## 1. Goal

Build a working prototype that ingests UPI-style transaction data, detects suspicious account networks (mule accounts, layering, circular transactions, rapid fund movement), scores every account 0-100 with a Low/Medium/High band and a plain-English explanation, and presents everything in an investigation dashboard.

The hackathon submission is a **PPT (due 20 Dec 2026)** judged on novelty, approach, feasibility and complexity, implementation and future use cases, and clarity. The prototype exists to make the PPT credible. Everything here is built so that screenshots and a 2-minute demo can be taken from it.

### Non-goals
- No real customer data. No real bank or UPI integration.
- No deep learning or heavy ML. The approach is graph analytics plus explainable rules. (An optional ML layer is listed as future work only.)
- No authentication, database server, or deployment infrastructure. Local run only.

---

## 2. Constraints

| Item | Value |
|---|---|
| Team | 6 people |
| Time | 5 days (15-20 Dec 2026). Code freeze 19 Dec night. PPT and submission on 20 Dec |
| Stack | Python 3.11+, NetworkX, pandas, numpy, Streamlit, Plotly, pyvis (graph view), scikit-learn (metrics only), pytest |
| IDE | Google Antigravity |
| Run | `pip install -r requirements.txt`, `python -m src.pipeline`, `streamlit run app/Home.py` |
| Determinism | Everything seeded (`SEED = 42` in `config.py`). Same seed gives the same data and the same scores |
| Open source credit | Every library used must be listed in README and on a PPT slide (hackathon rule) |

---

## 3. Repository layout

```
techfiesta-txn-network/
├── PROJECT_SPEC.md
├── README.md
├── requirements.txt
├── config.py                  # all thresholds, weights, seed (single place)
├── src/
│   ├── __init__.py
│   ├── datagen/
│   │   ├── generate.py        # builds accounts.csv, transactions.csv, labels.csv
│   │   ├── legit.py           # normal behaviour + hard negatives
│   │   └── fraud.py           # fraud pattern injectors
│   ├── graph_build.py         # load CSVs, build nx.MultiDiGraph + aggregated DiGraph
│   ├── detectors/
│   │   ├── base.py            # Detection dataclass + common helpers
│   │   ├── cycles.py
│   │   ├── passthrough.py
│   │   ├── fan.py             # fan-in / fan-out / mule-hub
│   │   ├── paths.py           # multi-hop layering chains
│   │   ├── structuring.py     # repeated just-below-threshold amounts
│   │   ├── communities.py     # Louvain
│   │   └── propagation.py     # risk propagation
│   ├── scoring.py             # combine signals to 0-100, band, explanation
│   ├── explain.py             # evidence to plain-English text
│   ├── evaluate.py            # metrics against labels.csv
│   └── pipeline.py            # runs everything end to end, writes outputs/
├── app/
│   ├── Home.py                # Overview
│   ├── pages/
│   │   ├── 1_Network_Graph.py
│   │   ├── 2_Suspicious_Accounts.py
│   │   ├── 3_Account_Investigation.py
│   │   ├── 4_Rings_and_Chains.py
│   │   ├── 5_Threshold_Sliders.py
│   │   └── 6_Evaluation.py
│   └── ui_helpers.py          # shared loaders (cached), colour map, formatters
├── data/                      # generated, gitignored except a small sample
├── outputs/                   # scores.csv, detections.json, metrics.json
├── tests/
└── docs/
    └── screenshots/           # for README and PPT
```

---

## 4. Data contracts (the interface between team members)

These schemas are **frozen on Day 1**. Do not change a column name without telling the whole team.

### 4.1 `data/accounts.csv`
| column | type | notes |
|---|---|---|
| account_id | str | e.g. `ACC00012` |
| account_type | str | `individual`, `merchant`, `salary_employer`, `salary_employee`, `landlord`, `new_individual` |
| created_date | date | mules are often recently created |
| bank | str | one of ~6 fake bank names |
| city | str | one of ~10 Indian cities |
| kyc_tier | str | `full`, `min` |
| avg_balance | float | typical balance (used for retention checks) |

### 4.2 `data/transactions.csv`
| column | type | notes |
|---|---|---|
| txn_id | str | unique |
| ts | datetime | ISO format, 30-day window |
| src | str | account_id |
| dst | str | account_id |
| amount | float | INR |
| channel | str | `UPI_P2P`, `UPI_P2M`, `IMPS`, `NEFT` |
| status | str | `success` only (failed txns are ignored in v1) |

### 4.3 `data/labels.csv` (ground truth, **never read by detectors or scoring**)
| column | type | notes |
|---|---|---|
| account_id | str | |
| is_fraud | int | 0/1 |
| pattern | str | `ring`, `mule_hub`, `layering`, `structuring`, `hard_negative_merchant`, `hard_negative_salary`, `hard_negative_split`, `normal` |
| group_id | str | e.g. `RING_03`, `CHAIN_02`, `HUB_01`. Used for ring-level recall |

**Hard rule:** only `evaluate.py` and the Evaluation page may read `labels.csv`. Add a test that greps `src/detectors` and `src/scoring.py` for "labels" and fails if found.

### 4.4 `Detection` object (every detector returns a list of these)
```python
@dataclass
class Detection:
    detector: str            # "cycle", "passthrough", "fan_in", "fan_out", "mule_hub",
                             # "layering_path", "structuring", "community"
    accounts: list[str]      # accounts involved
    strength: float          # 0.0-1.0 (normalised, higher = more suspicious)
    group_id: str            # stable id, e.g. "cycle_0007"
    evidence: dict           # detector-specific facts (amounts, times, counts, path)
    txn_ids: list[str]       # supporting transactions (for the investigation page)
```
Detectors write to `outputs/detections.json`. Scoring reads only that file plus the graph.

### 4.5 `outputs/scores.csv`
`account_id, risk_score (0-100 int), band (Low/Medium/High), top_signals (semicolon list), explanation (text), community_id, ring_ids, chain_ids`

---

## 5. Synthetic data generator

Target size (configurable in `config.py`): **~2,500 accounts, ~60,000 transactions, 30 days.**

### 5.1 Legitimate behaviour
- **Individuals (~1,700):** 5-40 txns/month, mostly small P2P (₹50-₹5,000) to a small stable circle plus occasional merchants. Log-normal amounts. Daytime-weighted timestamps.
- **Normal merchants (~120):** receive many small payments from many unique payers (**high fan-in, but low pass-through**: they rarely send the money onward quickly, only occasional supplier payouts).
- **Salary employers (~15) and employees (~300):** employer to each employee on 1st or 28th-31st (**high fan-out, perfectly regular, equal-ish amounts**). Employees then spend normally.
- **Landlords (~40):** monthly same-amount inflow from a tenant.

### 5.2 Hard negatives (these are what make the evaluation honest)
Inject on purpose so detectors are forced to be precise:
1. **Busy merchants** with extreme fan-in (200-600 unique payers). Must NOT be flagged as mule hubs.
2. **Salary accounts** with big fan-out on fixed dates. Must NOT be flagged as fan-out fraud.
3. **Friend bill-splitting:** A pays restaurant, B/C/D pay A back, and sometimes A pays B back for something else (small cycles of ₹100-₹2,000 spread over days). Must NOT be flagged as circular fraud.
4. **Family transfers:** repeated same-amount transfers between 2-3 accounts.
5. **Large legitimate one-off:** a rent deposit or a vehicle payment (single big amount, no onward movement).

Label these `hard_negative_*` with `is_fraud = 0`.

### 5.3 Fraud injectors (`fraud.py`), each with a `group_id`
| Pattern | What to inject | Counts |
|---|---|---|
| **Circular ring** | Cycle of 3-6 accounts. Money goes A to B to C to A within 6-48 hrs, repeated 2-4 laps, amounts nearly equal (2-5% leakage per hop) | 5 rings |
| **Mule hub** | 15-40 victim/source accounts send mid-size amounts (₹2k-₹20k) to one new account. Within 5-60 min it forwards ~95% to 1-3 collector accounts | 4 hubs |
| **Layering chain** | Linear chain of 4-7 accounts. Each hop forwards 90-98% of what it received within 1-30 min. Sometimes forks and re-merges | 6 chains |
| **Structuring (smurfing)** | One source splits a large sum into 8-20 transfers just below a threshold (default ₹49,000 against an illustrative ₹50,000 reporting level) across 1-2 days to several recipients, who consolidate to one account | 4 cases |
| **Rapid movement** | Newly created account (<10 days old), big inflow, near-zero retained balance within 1 hr | blended into mule hubs and chains |

Overlap on purpose: one mule hub account is also part of a layering chain, so community and propagation logic has something to do.
Add noise: mix 3-5% random legitimate transactions into fraud accounts so they are not trivially separable.

### 5.4 Generator requirements
- `python -m src.datagen.generate --seed 42 --out data/` writes all three CSVs and prints a summary table (counts per pattern).
- Fraud rate: about 5-6% of accounts (class imbalance is realistic).
- Unit test: row counts, no negative amounts, no self-transfers, timestamps inside the window, every `group_id` has the expected member count.

---

## 6. Graph construction (`graph_build.py`)

- `G_multi`: `nx.MultiDiGraph`, one edge per transaction (attributes: txn_id, ts, amount, channel).
- `G_agg`: `nx.DiGraph`, one edge per (src, dst) with `total_amount`, `txn_count`, `first_ts`, `last_ts`, `txn_ids`.
- `G_und`: undirected weighted projection for Louvain.
- Node attributes from `accounts.csv` plus computed `in_amount`, `out_amount`, `in_deg`, `out_deg`, `unique_in`, `unique_out`.
- Cache a pickle in `outputs/` so the dashboard loads fast.

---

## 7. Detectors

All thresholds live in `config.py` under a `THRESHOLDS` dict so the Threshold Sliders page can override them at runtime. Each detector exposes `detect(G_multi, G_agg, accounts_df, txns_df, params) -> list[Detection]`.

### 7.1 Circular transactions (`cycles.py`)
- Run `nx.simple_cycles(G_agg, length_bound=6)` (NetworkX >= 3.1), keep length 3-6.
- Keep a cycle only if **a time-respecting traversal exists**: some ordering of edge timestamps where each hop occurs after the previous within `cycle_window_hours` (default 48).
- Amount similarity: min hop amount / max hop amount >= `cycle_amount_ratio` (default 0.8).
- Down-weight 2-cycles and small total amounts (< ₹1,000) so bill-splitting is not flagged.
- Strength = f(length, number of laps, amount ratio, total value).
- Guard against explosion: cap at 5,000 cycles and log a warning.

### 7.2 Pass-through / rapid movement (`passthrough.py`)
Per account, within sliding windows:
- `pass_ratio = outflow / inflow` in the next `dwell_minutes` (default 60) after each inflow.
- `median_dwell` = median time between an inflow and the matching outflow (FIFO matching).
- `retention = closing balance proxy / inflow` (near 0 means money not kept).
- Flag when `pass_ratio >= 0.85`, `median_dwell <= 60 min`, at least `min_inflow_events` (default 3), and inflow total >= `min_total` (default ₹10,000).
- Boost for accounts younger than 30 days.
- Merchants and salary accounts are damped by the "retained balance" and "regular schedule" checks below.

### 7.3 Fan-in / fan-out / mule hub (`fan.py`)
- **Fan-in:** unique senders in a window (`fan_window_hours`, default 24) >= `fan_in_min` (default 10).
- **Fan-out:** unique recipients in window >= `fan_out_min` (default 10).
- **Mule hub** = fan-in followed by fast fan-out/forward (combines with pass-through).
- **False-positive controls (must implement):**
  - *Merchant guard:* high fan-in but low forward ratio (< 0.3) and many repeat/diverse small amounts means legitimate merchant, strength cut by 70-90%.
  - *Salary guard:* fan-out where timing is regular (same day-of-month, low std of intervals) and amounts are near-equal and source is a single employer means strength cut.
  - Amount-diversity (coefficient of variation) and counterparty-age features feed these guards.

### 7.4 Multi-hop layering paths (`paths.py`)
- Time-respecting DFS/BFS from "source-like" accounts (high out/in imbalance or flagged by fan-in), max depth `max_hops` (default 7).
- Each next edge must be after the previous edge, within `hop_window_minutes` (default 60).
- Amount retention per hop in `[0.85, 1.0]`, cumulative retention >= 0.6.
- Keep paths of length >= 4. De-duplicate overlapping paths by keeping the highest-strength one per chain.
- Strength = f(length, speed, retention consistency).

### 7.5 Structuring (`structuring.py`)
- Group by source within 48 hrs: >= `struct_min_txns` (default 6) transfers whose amounts fall within `[0.9 * T, T)` where T = `struct_threshold` (default ₹50,000), plus low amount variance.
- Optional second leg: recipients consolidate to one account.

### 7.6 Louvain communities (`communities.py`)
- `nx.community.louvain_communities(G_und, weight="total_amount", seed=SEED)`.
- Per community compute: size, internal-flow ratio, mean pass-through, share of members with other detections, density.
- Community strength = normalised combination. Use communities to (a) group a ring/chain into one case for the Rings & Chains page, and (b) feed propagation.
- Only communities of size 3-60 are reported as suspicious. A giant component is ignored.

### 7.7 Risk propagation (`propagation.py`)
- Seeds = accounts with max detector strength >= `seed_threshold` (default 0.6).
- Iterative propagation along weighted edges (weights = share of the neighbour's flow), `decay = 0.5`, `max_hops = 2`, 5 iterations, capped contribution `prop_cap = 0.3`.
- Output per-account `propagated_risk` in `[0, 1]`.
- Must NOT push merchants to High just for being near a flagged account. Apply the same merchant/salary guards.

---

## 8. Scoring (`scoring.py`)

```
raw = Σ (weight_d * max_strength_d)  over detectors
      + w_prop * propagated_risk
      + w_comm * community_strength
risk_score = round(100 * min(1, raw / normaliser))
```
Default weights (in `config.py`, adjustable via sliders):

| Signal | Weight |
|---|---|
| cycle | 0.20 |
| passthrough | 0.20 |
| mule_hub / fan | 0.15 |
| layering_path | 0.15 |
| structuring | 0.10 |
| community | 0.10 |
| propagation | 0.10 |

**Corroboration rule:** an account with only ONE weak detector is capped at 49 (Medium at most). High (>= 70) requires at least two independent detectors, or one very strong detector (strength >= 0.9).
**Legit dampeners:** applied after summation (merchant guard, salary guard), reducing score by up to 40%.
**Bands:** Low 0-34, Medium 35-69, High 70-100 (thresholds in config).

### Explanations (`explain.py`)
Template-based, deterministic, no LLM needed. Each explanation names the specific evidence in plain English, e.g.:

> "High risk (86). This account received money from 23 different accounts within 2 hours, then forwarded 96% of it within 14 minutes (median holding time 9 min). It was created 6 days ago. It is also part of a 4-account circular flow (ACC0412 to ACC1180 to ACC0933 to ACC0412), repeated 3 times in 2 days."

Rules: max 3 sentences, always include numbers, never claim guilt ("shows patterns consistent with…", not "is a criminal"). Include a one-line "why this might still be legitimate" caveat when a guard fired (e.g., "Pattern resembles a busy merchant").

---

## 9. Dashboard (Streamlit)

Cache loaders with `@st.cache_data`. Sidebar on all pages: band filter, date range, min score. Consistent colours: Low = green, Medium = amber, High = red.

| Page | Contents |
|---|---|
| **Home (Overview)** | KPIs: accounts, transactions, total value, # High / Medium / Low, # rings, # chains. Charts: risk score histogram, flagged accounts per detector, suspicious value over time. Top 10 riskiest accounts table |
| **1 Network Graph** | pyvis (fallback Plotly) interactive graph. Node colour = band, size = score, edge width = amount. Filters: min score, pattern/detector type, community. Cap to 300 nodes with a "show neighbourhood of account X" option. Legend included |
| **2 Suspicious Accounts** | Sortable table (id, score, band, top signals, explanation). Search box, band filter, CSV download |
| **3 Account Investigation** | Select an account. Shows score gauge, plain-English explanation, signal breakdown bar chart, timeline of in/out transactions (Plotly), ego-network (1-2 hops), counterparties table, detections it belongs to, and the "legit caveat" if any |
| **4 Rings & Chains** | Tabs: Circular rings, Layering chains, Mule hubs, Structuring cases. Each case card: members, total value, duration, strength, a small flow diagram, link to open in Investigation |
| **5 Threshold Sliders** | Sliders for key thresholds (cycle window, pass ratio, dwell minutes, fan-in min, hop window, band cutoffs, weights). "Re-run detection" button re-scores live and shows before vs after counts and, if labels are present, F1 change. Reset-to-default button. Runtime must be < 15 s on default data |
| **6 Evaluation** | Reads `labels.csv`. Precision, recall, F1 at account level at the current thresholds, confusion matrix, PR curve, per-pattern recall table (ring, hub, layering, structuring), ring-level recall (fraction of groups with >= 70% members flagged), **false positives list with hard-negative breakdown**, ablation (each detector alone vs combined), baseline comparison (naive rule "amount > X or txns > Y"). Prominent note: "Synthetic data; results are optimistic and are not production accuracy" |

UX polish (cheap but scores well): consistent page titles, `st.set_page_config(layout="wide")`, loading spinners, empty-state messages, a "How to read this dashboard" expander on Home.

---

## 10. Evaluation (`evaluate.py`)

- Account-level: precision, recall, F1, at "High only" and at "Medium or above".
- Group-level: for each fraud `group_id`, recall = share of members flagged; report mean per pattern.
- Hard-negative false-positive rate per hard-negative type (this is the honest number to show judges).
- Ablation: run scoring with each detector disabled, then report F1 drop.
- Baseline: simple rule ("any account with > N txns/day or amount > ₹50k flagged"), then report its F1 for comparison.
- Output `outputs/metrics.json`. The Evaluation page reads this and also recomputes live for slider changes.
- Seed robustness: run on 3 seeds, report mean and range (nice slide).

---

## 11. Quality requirements

- `pytest` covers: data generator invariants, each detector on a tiny handcrafted graph (a known 3-cycle, a known chain, a known merchant that must NOT fire), scoring corroboration cap, no-label-leakage test.
- `python -m src.pipeline` runs the whole thing in under 2 minutes on default data and writes all outputs.
- Type hints and short docstrings on public functions. No notebooks in the main path.
- Logging, not prints. No hardcoded paths. Everything configurable from `config.py`.

---

## 12. README.md requirements (mandatory)

Sections, in this order:
1. **Overview**: problem, approach in 5 lines
2. **Quick start**: install, generate data, run pipeline, run dashboard
3. **Architecture diagram** (simple ASCII or image): data to graph to detectors to scoring to dashboard
4. **Data**: schemas, how the synthetic data and fraud patterns are generated, hard negatives
5. **Detectors**: one paragraph each with the main thresholds
6. **Scoring and explanations**: weights, corroboration rule, bands
7. **Evaluation results**: table (copy from the Evaluation page) and screenshots
8. **Assumptions** (explicit list, e.g.):
   - Data is synthetic; patterns are simplified versions of publicly described typologies
   - The ₹50,000 structuring threshold is illustrative, not a legal or RBI limit
   - Only successful transactions are modelled; no device, IP, geolocation, or KYC-document data
   - Account balance is approximated from the flows
   - 30-day window; time zone IST
9. **Limitations** (explicit list, e.g.):
   - Self-generated ground truth means metrics are optimistic and do not represent real-world accuracy
   - Rule and graph based, so adaptive fraudsters can evade fixed thresholds
   - Cycle enumeration is expensive at national UPI scale (would need streaming and sampling)
   - Flagging is a lead for human investigators, not proof of fraud
   - No privacy engineering (pseudonymisation, access control, audit logs) yet
   - Cross-bank visibility is assumed; in reality each bank sees only its part
10. **Future work**: streaming ingestion, graph neural networks / learned scoring on real labelled data, device and behavioural signals, case management and STR (suspicious transaction report) export, federated or cross-bank privacy-preserving detection
11. **Open-source credits**: NetworkX, pandas, numpy, Streamlit, Plotly, pyvis, scikit-learn, pytest, python-louvain (if used), each with license and link
12. **Team and license**

---

## 13. Team roles (6 people)

| # | Role | Owns |
|---|---|---|
| 1 | **Lead / integration / PPT** | Repo, `config.py`, interface contracts, merges, README, PPT, demo script, final submission (the team leader must enter the portal details) |
| 2 | **Data engineer** | `datagen/*`, `graph_build.py`, data tests, hard negatives |
| 3 | **Detectors A (structural)** | `cycles.py`, `paths.py`, `communities.py` |
| 4 | **Detectors B (behavioural)** | `passthrough.py`, `fan.py`, `structuring.py`, `propagation.py` |
| 5 | **Scoring and evaluation** | `scoring.py`, `explain.py`, `evaluate.py`, Evaluation page, tuning |
| 6 | **Dashboard** | `app/*`, `ui_helpers.py`, graph visualisation, screenshots |

Pair up: 3 and 4 share `detectors/base.py`; 5 and 6 share the scores contract; 2 supports everyone with data fixes.

---

## 14. Schedule (15-20 Dec 2026)

| Day | Date | Goals | Exit check |
|---|---|---|---|
| 1 | Tue 15 Dec (tonight) | Repo, config, schemas frozen, `Detection` base, generator v0 (legit + 1 fraud type), stub dashboard with fake `scores.csv` | Every role can run the repo and has a clear file to own |
| 2 | Wed 16 Dec | Full generator + hard negatives. Detectors v1: cycles, pass-through, fan. Dashboard Home + Suspicious Accounts on stub data | `detections.json` has real output |
| 3 | Thu 17 Dec | Remaining detectors (paths, structuring, Louvain, propagation). Scoring + explanations. Network Graph and Investigation pages | End-to-end pipeline runs; first metrics |
| 4 | Fri 18 Dec | Rings & Chains, Threshold Sliders, Evaluation page. Tuning against hard negatives. Tests. README draft. PPT outline and first draft of slides | All 7 pages work. F1 and hard-negative FP numbers available |
| 5 | Sat 19 Dec | **Code freeze by evening.** Bug fixes only. Screenshots, final metrics, README final, PPT complete and rehearsed (10 min talk + 5 min Q&A) | `git tag v1.0`; fresh-clone run tested |
| 6 | Sun 20 Dec | Final PPT check against the template and submit on the portal in the morning, well before any evening deadline | Submission confirmation saved |

**Cut list if time runs short (drop in this order):** pyvis graph to simple Plotly; structuring detector; multi-seed robustness; ablation; propagation. **Never cut:** hard negatives, explanations, evaluation page, README assumptions and limitations.

---

## 15. Build order for Antigravity (agent instructions)

1. Create the repo skeleton exactly as in section 3, with `requirements.txt`, `config.py`, and empty modules with docstrings.
2. Implement `datagen` and run it. Show the pattern summary table.
3. Implement `graph_build.py` and `detectors/base.py`.
4. Implement detectors **one at a time**. After each, write a tiny handcrafted unit test, run it, and then run the detector on the generated data and print the number of detections and a sample.
5. Implement `scoring.py` and `explain.py`, then `pipeline.py`.
6. Implement `evaluate.py` and print metrics. Iterate on thresholds using the hard-negative FP list.
7. Build the dashboard page by page, running `streamlit run app/Home.py` and checking each.
8. Generate README and docs.

Rules for the agent:
- Never import or read `labels.csv` outside `evaluate.py` and the Evaluation page.
- Keep all tunable numbers in `config.py`.
- Prefer clear, readable code over clever code. Teammates must be able to explain it in Q&A.
- After each step, run `pytest` and fix before continuing.
- Do not add dependencies outside section 2 without asking.

---

## 16. Acceptance criteria (definition of done)

- [ ] Fresh clone, `pip install -r requirements.txt`, `python -m src.datagen.generate`, `python -m src.pipeline`, `streamlit run app/Home.py` works with no manual edits
- [ ] All four fraud pattern families and all hard-negative types are present in the data
- [ ] Every detector exists, has a unit test, and fires on its injected pattern
- [ ] Busy merchants and salary accounts are mostly NOT High (report the FP rate)
- [ ] Every flagged account has a numeric score, a band, and a plain-English explanation with numbers
- [ ] All 7 dashboard pages work; sliders re-score live
- [ ] Evaluation page shows precision, recall, F1, per-pattern recall, false positives, ablation, baseline
- [ ] README contains the assumptions, limitations, and open-source credits sections
- [ ] Screenshots of every page saved in `docs/screenshots/`

---

## 17. PPT alignment (for the Lead)

Use the official template (TechFiesta_2026_Idea_Submission_Template.pptx). Map slides to the judging criteria:

| Criterion | Slide content |
|---|---|
| Novelty | Not just rules: graph structure + behavioural timing + community + risk propagation, with merchant/salary guards and **explainable** scores. Honest hard-negative evaluation |
| Approach | Pipeline diagram; one slide on the 4 fraud typologies and how each is detected |
| Feasibility and complexity | Working prototype screenshots, stack, runtime, evaluation table. Complexity of cycle and path search and how it is bounded |
| Implementation and future use cases | Architecture, roadmap (streaming, GNN, cross-bank, STR export, case management), scale-up plan |
| Clarity and Q&A | Clean visuals, one-line takeaways, a prepared Q&A list: "Why synthetic data?", "How do you avoid flagging merchants?", "How does this scale to UPI volumes?", "Privacy?", "False-positive cost?" |

Also include: team slide, **open-source credits slide** (required by the rules), limitations slide (judges respect honesty). Team name must not contain the institute's name.
