# PROMPTS.md: Antigravity prompts for AntiLayer

Use in this order. Prompts 1-2 are for **you (the skeleton owner)** tonight. The rest are for teammates once the skeleton is pushed.

---

## Part 0. Setup (do this before any prompt)

1. Create the GitHub repo (name: `antilayer-txn-network`). Add a Python `.gitignore`. Make `main` protected if you can (pull requests only).
2. Clone it and open the folder in Antigravity.
3. Copy `PROJECT_SPEC.md` and `SPEC_ADDENDUM.md` into the repo root. Commit them.
4. Check Python 3.11+ is installed: `python --version`.
5. If Antigravity has a place for workspace rules or instructions, paste the **Rules block** (Part 1) there. If not, paste it at the top of every prompt.

---

## Part 1. Rules block (paste once as workspace rules, or at the top of each prompt)

```
You are building AntiLayer, a hackathon prototype that detects suspicious transaction networks (mule accounts, layering, circular flows, rapid fund movement) in synthetic UPI-style data, with an analyst dashboard.

Source of truth: PROJECT_SPEC.md and SPEC_ADDENDUM.md in the repo root. Read both fully before doing anything. If they conflict, SPEC_ADDENDUM.md wins.

Rules:
1. Keep the data contracts in spec section 4 exactly (column names, Detection object, scores.csv). Do not rename anything. Additions are listed in the addendum only.
2. Only evaluate.py and the Evaluation page may read data/labels.csv. Detectors and scoring must never read it.
3. All tunable numbers live in config.py. No magic numbers in modules.
4. Python 3.11+, only the libraries named in the spec. Ask before adding a dependency.
5. Clear, readable code with type hints and short docstrings. Teammates must be able to explain every file.
6. Every rupee figure is an estimate on synthetic data. Never present estimates as facts. Flags are leads, never proof of guilt.
7. After each step run pytest and the app, fix failures, then show me what changed.
8. Work in small steps. Do not build features that were not asked for in the current prompt.
```

---

## Part 2. THE MASTER PROMPT: build the skeleton (paste this first)

```
Read PROJECT_SPEC.md and SPEC_ADDENDUM.md in full. Then build ONLY the project skeleton so a team of 6 can start working in parallel tomorrow. Do not implement real detection logic yet.

GOAL
After this task, a fresh clone must run:
  pip install -r requirements.txt
  python -m src.datagen.generate --seed 42 --out data/
  python -m src.pipeline
  streamlit run app/Home.py
and show a working, good-looking dashboard with ALL pages, driven by tiny but realistic stub outputs. The unique features must already be visible in the UI.

BUILD THIS
1. Repo structure exactly as in spec section 3 plus the additions in addendum section F. Every module has a docstring, type-hinted function signatures, and a clear TODO naming the spec section it implements.
2. requirements.txt with pinned minimum versions, config.py (SEED, THRESHOLDS, WEIGHTS from addendum section E, band cutoffs, retention_window_hours), and a .gitignore.
3. src/detectors/base.py with the Detection dataclass from spec section 4.4 and a registry so detectors can be added by dropping a file in the folder.
4. A TINY working data generator (about 200 accounts, 3,000 transactions) that writes accounts.csv, transactions.csv and labels.csv with the exact schemas from the spec. Include: 1 circular ring, 1 mule hub, 1 layering chain, 1 busy merchant and 1 salary account as hard negatives. The full generator comes later.
5. src/pipeline.py that runs end to end and writes outputs/scores.csv (with ALL columns from spec 4.5 and the addendum: retained_estimate, stoppable_value, freeze_priority, case_id, explanation_suspicious, explanation_innocent), outputs/detections.json and outputs/metrics.json. For now the detectors return STUB detections for the planted patterns by reading planted structure from a hidden helper in datagen (clearly marked STUB, to be replaced). Scores, bands, explanations (both sides), peer percentiles, retained estimates and freeze priorities must be filled with plausible computed or stub values.
6. Streamlit app with ALL 9 pages from the spec and addendum (Home, Network Graph, Suspicious Accounts, Account Investigation, Rings and Chains, Threshold Sliders, Evaluation, Freeze Priority, Money Replay). Each page must load from outputs/ and render real content:
   - Home: KPIs including "Total stoppable value (estimate)", risk histogram, top 10 accounts, a "How to read this dashboard" expander.
   - Network Graph: interactive pyvis graph coloured by band.
   - Account Investigation: gauge, both-sides explanation, signal bar chart, peer percentile table, in/out timeline, ego network.
   - Freeze Priority: cases ranked by stoppable value, as_of slider, freeze simulation panel showing prevented_first_hop and downstream_exposure SEPARATELY with the upper-bound label.
   - Money Replay: case dropdown, time slider and Play button animating the transactions, first-alert marker, running counters.
   - Threshold Sliders and Evaluation can be visibly marked "wired up in the next phase" but must render without errors and show the layout.
7. Design: consistent theme via .streamlit/config.toml, colours Low=green, Medium=amber, High=red, wide layout, clean typography, a sidebar with the AntiLayer name and a one-line tagline. Make it look like a polished product, not a default Streamlit page.
8. tests/: pytest files for data generator invariants, the Detection registry, a label-leakage check (grep detectors and scoring for "labels"), and one smoke test that runs the pipeline on the tiny data. All must pass.
9. README.md with the section headings from spec section 12 (fill what is known, leave clear TODO markers elsewhere), plus a "Team and ownership" table copied from spec section 13 and a "How to contribute" section: branch per feature named feat/<area>-<name>, pull request into main, run pytest before pushing, never edit another owner's files without telling them.
10. CONTRIBUTING.md with the same workflow and the "frozen contracts" rule.

WORKING STYLE
- Work in this order: structure and config, generator, base and pipeline, pages one at a time, tests, README.
- After each major step, run pytest and the app. Fix anything broken before moving on.
- Do not invent extra features. If something in the spec is ambiguous, choose the simplest option and write it in README under Assumptions.
- At the end, print: the file tree, how to run it, a list of every STUB with the file and the spec section that replaces it, and any assumptions you made.
```

---

## Part 3. Prompt to run second: a quality pass on the skeleton

```
Review the whole repo against PROJECT_SPEC.md and SPEC_ADDENDUM.md. List every place where a column name, schema or file path differs from the spec, every missing page or module, every test that is not meaningful, and every STUB that is not clearly marked. Then fix the issues. Finally run pytest and the dashboard end to end and give me a short checklist of what works, what is stubbed, and what to build next, in the order a team of 6 should tackle it.
```

---

## Part 4. Prompts for each teammate (after the skeleton is pushed)

Each person starts a branch, pastes the Rules block, then their prompt.

### Person 2: Data engineer
```
Replace the tiny generator with the full one from spec section 5: about 2,500 accounts, 60,000 transactions, 30 days, 5 rings, 4 mule hubs, 6 layering chains, 4 structuring cases, and ALL five hard-negative types (busy merchants, salary accounts, friend bill-splitting, family transfers, large one-off payments). Fraud accounts need 3-5% normal noise transactions. Add the deliberate overlap (a mule hub account also inside a layering chain). Record true transaction amounts per group_id in labels.csv extras (extra file data/fraud_flows.csv with txn_id, group_id) so the Evaluation page can measure stoppable value. Write generator tests for counts, no self-transfers, no negative amounts, and timestamps in window. Do not touch detectors or app files.
```

### Person 3: Structural detectors
```
Implement cycles.py, paths.py and communities.py exactly as spec sections 7.1, 7.4 and 7.6, replacing the STUBS. Each Detection must include evidence with first_flag_ts (the earliest time the conditions were met) so Money Replay can mark the first alert. Add handcrafted-graph tests: a known 3-cycle, a known 5-hop chain, a bill-splitting small cycle that must NOT fire, and a giant component that must be ignored. Print detection counts on the generated data. Do not edit files outside src/detectors/ and tests/.
```

### Person 4: Behavioural detectors and peer baseline
```
Implement passthrough.py, fan.py, structuring.py and propagation.py as spec sections 7.2, 7.3, 7.5 and 7.7, and src/peers.py as addendum section C. The merchant guard and salary guard must use peer percentiles within account_type. Include first_flag_ts in each Detection's evidence. Tests: a busy merchant with 400 payers must NOT be High, a salary account must NOT fire fan-out, an individual with fast pass-through MUST fire, and test_peers.py from the addendum. Do not edit files outside src/detectors/, src/peers.py and tests/.
```

### Person 5: Scoring, explanations, freeze logic, evaluation
```
Implement scoring.py (weights from addendum E, corroboration rule, dampeners, bands), explain.py (both-sides explanations from addendum D, numbers in every sentence, no claims of guilt), freeze.py (addendum A, including the freeze simulation with prevented_first_hop and downstream_exposure kept separate), and evaluate.py (spec section 10 plus stoppable-value-over-time using data/fraud_flows.csv). Tests: corroboration cap, prevented_first_hop <= downstream_exposure, hand-built 4-hop chain with exact expected amounts. Do not edit app files.
```

### Person 6: Dashboard polish and unique-feature pages
```
Make every page in app/ production quality using the real outputs. Priorities: (1) Money Replay with Plotly animation frames, first-alert marker and running counters; (2) Freeze Priority with the freeze simulation panel and before/after chart; (3) Account Investigation with the both-sides explanation and peer percentile table; (4) Network Graph filters and a legend; (5) Threshold Sliders that re-run scoring live in under 15 seconds. Keep one consistent colour system and layout. Add loading spinners and empty states. Take screenshots of every page into docs/screenshots/ at the end. Do not edit src/ except through small clearly-named helper functions in app/ui_helpers.py.
```

### Person 1: Lead / integration
```
Review pull requests against the spec. Keep README Assumptions and Limitations accurate, including: all rupee figures are estimates on synthetic data, balances are inferred from flows, account_type is assumed known. Maintain the open-source credits section. Write the demo script (3 minutes): Home, Money Replay of a layering chain, Freeze Priority simulation, Account Investigation with both-sides explanation, Evaluation page. Prepare the PPT update using real numbers from the Evaluation page only.
```

---

## Part 5. Handy utility prompts

**Debug:**
```
The app/pipeline fails with: <paste error>. Find the root cause, fix it in the smallest possible change, add a test that would have caught it, and run pytest.
```

**Explain for Q&A practice:**
```
Explain how <module> works as if I am answering a judge: 5 plain-English sentences, one worked example with real numbers from our data, and the two hardest follow-up questions a judge could ask with good answers.
```

**Honesty check before the PPT:**
```
List every number the dashboard shows that is an estimate or comes from synthetic data. Check the README and dashboard labels clearly say so. Fix any place that presents an estimate as a fact.
```

---

## Part 6. Git workflow for 6 people (keep it simple)

- `main` always runs. Nobody pushes to it directly.
- Branch names: `feat/data-generator`, `feat/detectors-structural`, `feat/detectors-behavioural`, `feat/scoring-eval`, `feat/dashboard`.
- Small pull requests at least twice a day. Run `pytest` before pushing.
- **Frozen contracts:** spec section 4 and the addendum column additions. Change them only after telling the whole group.
- Merge order that avoids conflicts: data, then detectors, then scoring, then dashboard polish.
- Code freeze: evening of 19 Dec. Tag `v1.0`.
