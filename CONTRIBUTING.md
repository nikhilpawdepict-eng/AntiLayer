# Contributing to AntiLayer

Welcome to the AntiLayer team workflow. Because 6 people work in parallel on this repository, please follow these rules strictly.

## Branch & PR Workflow

1. **One branch per feature:** Name your branch `feat/<area>-<name>` (for example: `feat/datagen-structuring`, `feat/detectors-cycles`, `feat/ui-replay-polish`).
2. **Pull request into `main`:** Do not commit directly to `main`. Open a PR and get a quick review from the Lead or paired teammate.
3. **Test before pushing:** Always run:
   ```bash
   python -m pytest
   python -m src.pipeline
   ```
   and confirm `streamlit run app/Home.py` launches cleanly.
4. **Respect file ownership:** Check the "Team and ownership" table in `README.md`. **Never edit another owner's files without telling them first.**

## Frozen Contracts Rule

The schemas in `PROJECT_SPEC.md` Section 4 and `SPEC_ADDENDUM.md` Section A & D are **frozen**:

- `data/accounts.csv`: `account_id, account_type, created_date, bank, city, kyc_tier, avg_balance`
- `data/transactions.csv`: `txn_id, ts, src, dst, amount, channel, status`
- `data/labels.csv`: `account_id, is_fraud, pattern, group_id`
- `Detection` dataclass (`src/detectors/base.py`): `detector, accounts, strength, group_id, evidence, txn_ids`
- `outputs/scores.csv`: `account_id, risk_score, band, top_signals, explanation, explanation_suspicious, explanation_innocent, community_id, ring_ids, chain_ids, retained_estimate, stoppable_value, freeze_priority, case_id`

Do **not** rename or remove any frozen column or dataclass field without full team agreement.

## Hard Rules

1. **No label leakage:** Only `src/evaluate.py` and `app/pages/6_Evaluation.py` may read or reference `data/labels.csv`. The test `tests/test_no_leakage.py` enforces this.
2. **No magic numbers:** Put all tunable thresholds, weights, and cutoffs in `config.py`.
3. **Adding a new detector:** Drop a file in `src/detectors/` exposing `@register_detector("<name>")` and `detect(G_multi, G_agg, accounts_df, txns_df, params) -> list[Detection]`. It is auto-discovered by `src/detectors/base.py`.
4. **No extra dependencies:** Stick to `requirements.txt` unless the team agrees to add a new library.

