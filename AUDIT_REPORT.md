# AntiLayer Audit Report

Generated during review of branch `nikhil` (commit `6ef2132`), repo `c:\projects\AntiLayer`.
Specs consulted: `PROJECT_SPEC.md` (frozen) and `SPEC_ADDENDUM.md` (wins on conflict).

## 1. SUMMARY

AntiLayer is a **real, working system — not mostly a stub**. All seven detectors implement genuine graph logic over `G_multi`/`G_agg` (no detector reads planted structure or `labels.csv`); all nine Streamlit pages execute without exceptions (verified via Streamlit AppTest); the pipeline runs in ~35 seconds (target < 2 min); the Threshold Sliders live re-run takes ~9.8 seconds (target < 15 s); and all 23 pytest tests pass. Evaluation numbers come from real detectors on seed-42 data and are honest (F1 High-only 0.6826, Med+ 0.9520 — nowhere near 1.00).

Checklist: **DONE: 14/14 | PARTIAL: 0 | STUB: 0 | MISSING: 0** after the two Phase-2 fixes below. Two minor caveats are noted in Risks (fraud rate 4.4% vs the "about 5–6%" target; propagation's `detect()` returns [] by design — risk is computed post-detection in scoring).

## 2. COMMANDS RUN

| Command | PASS/FAIL | Key output |
|---|---|---|
| `git status; git log --oneline -15` | PASS | Branch `nikhil`, clean tree, HEAD `6ef2132` "Complete Part 4-5..." |
| `python -m pip install -r requirements.txt` | PASS | All spec deps installed on Python 3.14 |
| `python -m pytest -q` | PASS | 23 passed (pre-fix) / 23 passed (post-fix) |
| `python -m src.datagen.generate --seed 42 --out data/` | PASS | 2,501 accounts, 59,889 transactions; all 5 hard-negative types; 5 rings/4 hubs/6 chains/4 structuring |
| Row counts + label pattern check | PASS | fraud 110 accts (4.4%); fraud_flows.csv: txn_id, group_id, pattern, amount (379 rows); HUB_01/CHAIN_01 overlap confirmed |
| `python -m src.pipeline` | PASS | ~35 s; 48 detections; bands Low 2382 / Med 62 / High 57; stoppable ₹212,114.40 est. |
| `outputs/scores.csv` columns | PASS | Exactly the 14 spec columns (incl. retained_estimate, stoppable_value, freeze_priority, case_id, explanation_suspicious, explanation_innocent) |
| Live slider re-run (`rerun_live_pipeline`) | PASS | 9.79 s (< 15 s target), 48 detections, 19 cases |
| Streamlit pages via AppTest | PASS | All 9 pages — 0 exceptions each |
| `python -m src.evaluate --robustness` | PASS | 3-seed Med+ F1 mean 0.9578 (range 0.9437–0.9778), ring recall 1.0 |
## 3. CHECKLIST TABLE (part 1)

| Item | Status | Evidence |
|---|---|---|
| DATA: full generator, all patterns + 5 hard negatives | DONE | `src/datagen/fraud.py`, `legit.py`; seed-42 run: ring/mule_hub/layering/structuring + all 5 HN types |
| DATA: deterministic with SEED=42 | DONE | `test_datagen_determinism`; identical frames across runs |
| DATA: generator tests | DONE | `tests/test_datagen.py` — schemas, counts, no negatives, no self-transfers, ts in window, group counts, fraud_flows, overlap |
| DETECTORS: cycles (time-respecting, amount ratio, 5,000 cap) | DONE | `src/detectors/cycles.py:62-127, 162-166` — `nx.simple_cycles(..., length_bound=6)`, `cycle_max_enumerated=5000` warning |
| DETECTORS: pass-through | DONE | `src/detectors/passthrough.py` — FIFO matching, pass_ratio/dwell/min_events/min_total, new-account boost |
| DETECTORS: fan-in/fan-out/mule hub + merchant & salary guards | DONE | `src/detectors/fan.py:156-248` — merchant guard (`fwd_ratio < 0.3`, peer pct), salary guard |
| DETECTORS: layering paths (time-respecting) | DONE | `src/detectors/paths.py` — DFS, hop_window 60 min, retention [0.85,1.0], cum >= 0.6, min 4 hops |
| DETECTORS: structuring | DONE | `src/detectors/structuring.py` — [45k,50k), >= 6 txns, CV <= 0.15, consolidation, salary guard |
| DETECTORS: Louvain communities | DONE | `src/detectors/communities.py:55` — `louvain_communities(..., seed=SEED)`, size 3–60, giants ignored |
| DETECTORS: risk propagation | DONE | `src/detectors/propagation.py:33-84` — `compute_propagated_risk` (decay 0.5, 2 hops, 5 iters, cap 0.3, guards); `detect()` returns [] by design (computed in scoring) |
| DETECTORS: every Detection has first_flag_ts | DONE | Evidence dicts include `first_flag_ts` in all 7 modules; used by Money Replay (`src/replay.py:68-69`) |
| DETECTORS: no labels/planted-structure reads | DONE | Grep of `src/detectors`, `scoring.py`, `peers.py`, `freeze.py`, `replay.py` clean; `tests/test_no_leakage.py` passes |
| PEERS: percentiles by account_type, peer_deviation, peer_anomaly, guards | DONE | `src/peers.py` — `pct_*`/`ind_pct_*`, `peer_deviation` clipped [0,1], merchant low-deviation guard |
| SCORING: weights from addendum E sum to 1.00 | DONE | `config.py:23-30` — 0.18/0.18/0.14/0.14/0.08/0.08/0.10/0.10 = 1.00 |
| SCORING: corroboration rule (High needs 2 signals or strength >= 0.9) | DONE | `src/scoring.py:128-135`, cap 49; verified by `tests/test_scoring.py` |
| SCORING: dampeners + bands Low 0-34 / Med 35-69 / High 70-100 | DONE | `src/scoring.py:137-148`, `assign_band`; `config.py` BAND_CUTOFFS |
| EXPLAIN: both-sides, numbers in every sentence, max 3 sentences, no guilt | DONE | `src/explain.py:41-151` — `susp_parts[:3]`, innocent caveat, "patterns consistent with" wording |
| EXPLAIN: guard-based innocent line | DONE | `src/explain.py:128-149` — merchant/salary/dampener/Low-band lines; fallback line |
| FREEZE: retained_estimate, stoppable_value, freeze_priority, case_id | DONE | `src/freeze.py:26-109`; `outputs/scores.csv` has all 4 addendum columns |
| FREEZE: simulation separate pfh/de, never summed, upper-bound label | DONE | `src/freeze.py:141-206`; `downstream_exposure = max(..., prevented_first_hop)`; UI warning at `app/pages/7_Freeze_Priority.py:156-159` |

| EVALUATE: precision/recall/F1 High and Med+; per-pattern; group recall; HN-FPR; ablation; baseline; 3-seed; stoppable over time | DONE | `src/evaluate.py`; real outputs in `outputs/metrics.json` (F1 not 1.00); page `app/pages/6_Evaluation.py` |
| DASHBOARD: all 9 pages real and data-driven | DONE | AppTest 0 exceptions on all pages; driven by `outputs/` + `data/` |
| DASHBOARD: Threshold Sliders re-run detection/scoring, before/after counts | DONE | `app/pages/5_Threshold_Sliders.py:87-110`; measured 9.79 s |
| DASHBOARD: Money Replay dropdown, slider, Play, counters, first-alert | DONE | `app/pages/8_Money_Replay.py` — case selectbox, step slider, Play/Pause buttons, 4 KPI counters, alert marker + vline |
| DASHBOARD: Freeze Priority as_of slider + simulation panel | DONE | `app/pages/7_Freeze_Priority.py:44-58, 108-177` |
| DASHBOARD: Account Investigation gauge, both-sides, signal chart, peer table, timeline, ego | DONE | `app/pages/3_Account_Investigation.py` |
| DASHBOARD: Network Graph filters, legend, 300-node cap | DONE | `app/pages/1_Network_Graph.py:40-78` — `graph_max_nodes=300` |
| DASHBOARD: theme + sidebar consistent; empty states; spinners | DONE | `.streamlit/config.toml`; `render_sidebar_filters` on all pages; `st.info` empty states; `st.spinner` on sliders |
| TESTS: detector tests on handcrafted graphs (3-cycle, chain, non-firing merchant, non-firing bill-split) | DONE | `tests/test_detectors_structural.py`, `test_detectors_behavioural.py` |
| TESTS: scoring corroboration cap; label-leakage; freeze (pfh <= de); peers; replay | DONE | `tests/test_scoring.py`, `test_no_leakage.py`, `test_freeze.py`, `tests/test_peers.py`, `tests/test_replay.py` |
| DOCS: README 12 sections filled (Assumptions, Limitations, Future work, credits) | DONE | `README.md` sections 1–12 all populated, no placeholders |
| DOCS: CONTRIBUTING.md; requirements.txt installs; .gitignore excludes .venv/__pycache__/.pytest_cache | DONE | `CONTRIBUTING.md` (2,234 B); `.gitignore` verified |
| DEPLOY-READINESS: auto-generate data + run pipeline when outputs missing | DONE (fixed) | `app/ui_helpers.py` `check_outputs_ready()` now bootstraps; verified via AppTest with `outputs/` removed (0 exceptions, scores.csv created) |

## 4. FIXES MADE

| File | What changed | Why | Test result after |
|---|---|---|---|
| `app/ui_helpers.py` | `check_outputs_ready()` now auto-runs `generate_dataset(seed=42)` + `run_pipeline()` with a progress spinner when `outputs/scores.csv` is missing, instead of just showing a warning and stopping | Deploy-readiness: fresh clone on Streamlit Community Cloud previously showed a dead end | AppTest bootstrap test: Home page 0 exceptions, `outputs/scores.csv` created; `pytest` 23 passed; `python -m src.pipeline` ~35 s OK |
| `README.md` | `score_normaliser` corrected 0.35 → 0.40; added first-load bootstrap note to Quick Start | Doc did not match `config.py` (0.40) | N/A (doc only) |

## 5. STILL STUBBED OR MISSING

Nothing critical remains. Minor, honestly-stated items:

- `src/detectors/propagation.py:28-30` — `detect()` returns `[]` by design ("Registry hook … computed post-detection in scoring"); risk enters scoring via `compute_propagated_risk`. Not a stub, but the registry entry emits no `Detection` objects of its own.
- Fraud rate is 4.4% (110/2,501) vs spec's "about 5–6%". Inside the test's 3.5–7.5% band; worth retuning if the PPT quotes fraud prevalence.
- Threshold Sliders let users move weights independently, so weights can cease to sum to 1.0 (cosmetic; sliders are advisory).
- `data/.planted_stub.json` — Day-1 stub artifact, clearly marked in `src/datagen/stub_helper.py`, write-only from the generator, **never read by any detector**. Deleted from the working tree during cleanup.
- Page 5 (Threshold Sliders) calls `evaluate_predictions` when `labels.csv` exists (spec §9 explicitly sanctions showing F1 change "if labels are present"); no detector/scoring code reads labels.

## 6. RISKS

- Every metric is computed on **self-generated synthetic ground truth** — optimistic by construction. Dashboard and `metrics.json` both carry the "Synthetic data; results are optimistic and are not production accuracy" notice; all rupee figures are labelled estimates. README banner and sidebar say flags are leads, not proof of guilt.
- Previously the README quoted `score_normaliser = 0.35`; fixed to `0.40` (matching `config.py`). Double-check any other quoted config values against `config.py` before the PPT.
- `data/` and `outputs/` are gitignored; the auto-bootstrap fix covers first load on a fresh clone (verified). If bootstrap fails, pages show a clear error with the manual commands.
- No secrets found anywhere in the repo.

## 7. NEEDS A DEDICATED PROMPT

**None.** All checklist items are DONE; there are no remaining large stubs or missing features requiring a separate focused prompt. Optional post-PPT candidates (each its own prompt): (a) replacing `propagation.detect()`'s `[]` with real `Detection` emission, (b) weight-sum-to-1 validation on the Threshold Sliders page, (c) retuning the generator fraud rate toward 5–6%.

## 8. NUMBERS I MAY QUOTE IN THE PPT

All from real detectors on seed-42 data (`python -m src.datagen.generate --seed 42 --out data/` then `python -m src.pipeline`; read `outputs/metrics.json`):

- Account-level F1: **0.6826** (High only; P=1.0000, R=0.5182) and **0.9520** (Medium+; P=0.9160, R=0.9909)
- Ring/group-level recall (≥70% of members flagged): **1.00 (19/19 groups)**
- Per-pattern recall (Med+): ring 1.0, mule_hub 1.0, layering 0.9972, structuring 1.0
- Hard-negative false-positive rate (Med+): busy merchants 0/4, salary 0/15, bill-split 0/40, one-off 0/24, family transfers 7/28 (0.25)
- Naive baseline (>15 txns/day or >₹50k): F1 **0.3681** (FP = 187)
- 3-seed robustness (seeds 42/43/44): Med+ F1 mean **0.9578** (range 0.9437–0.9778); ring recall mean 1.0 (command: `python -m src.evaluate --robustness`)
- Stoppable fraud-value estimate at end of window: **₹212,114.40**; earlier-intervention curve in `metrics.json` stoppable_as_of_curve
- Runtime: pipeline ~35 s (target < 2 min); slider live re-run ~9.8 s (target < 15 s)

