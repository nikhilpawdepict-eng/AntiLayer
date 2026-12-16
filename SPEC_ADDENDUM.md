# SPEC_ADDENDUM.md: What makes AntiLayer different

> This file **extends** `PROJECT_SPEC.md`. Read both. Where they conflict, this addendum wins.
> Project: AntiLayer (TechFiesta, PS 4: suspicious transaction networks). Data is synthetic. Flags are leads for human analysts, not proof of guilt.

## 0. The one-line pitch

**AntiLayer does not just find suspicious accounts. It tells an analyst which account to freeze first, how much money is still stoppable, and shows the money moving through the network step by step.**

Three headline features sit on top of the core detectors:

| # | Feature | Plain meaning | Why it stands out |
|---|---|---|---|
| A | **Freeze Priority ("money still stoppable")** | Rank cases by rupees that can still be stopped, not only by risk score | Turns a detector into something an analyst can act on |
| B | **Money Replay** | A time slider shows rupees moving through a ring, chain or mule hub | Judges can *see* layering happen. Strong demo |
| C | **Peer-aware baseline** | Compare each account with others of its own type, not with everyone | Fewer false alarms on busy shops and salary accounts |

Plus one rule everywhere: **Both-sides explanations** (why suspicious, and why it could still be innocent).

---

## A. Freeze Priority (money still stoppable)

### Definitions (all estimates, because the data is synthetic and balances are inferred from flows)
- `as_of` = a chosen moment in time (default: end of data; linked to the Replay slider).
- `retained_estimate(account, as_of)` = `max(0, inflow - outflow)` over the last `retention_window_hours` (default 24) before `as_of`. This is the money plausibly still sitting in the account.
- `stoppable_value(account)` = `retained_estimate` for accounts in Medium or High band, else 0.
- `case_stoppable_value(case)` = sum of `stoppable_value` over the case's member accounts. Cases are rings, chains, mule hubs, structuring cases.
- `freeze_priority(account)` = `risk_score/100 * stoppable_value`. Display it as rupees ("expected stoppable"), never as a made-up probability.

### Freeze simulation ("what if we freeze this account at time t?")
For account X frozen at time `t`:
- `prevented_first_hop` = sum of amounts of transactions leaving X after `t`. **This is the headline number** (conservative).
- `downstream_exposure` = sum of amounts reachable by time-respecting paths from X after `t`, within the same case. Show it separately, labelled "upper bound, same money may be counted at several hops".
- **Never add the two together** and never present `downstream_exposure` as money saved.
- Show a before/after mini chart: cumulative money leaving the case with and without the freeze.

### Output columns (added to `outputs/scores.csv`)
`retained_estimate, stoppable_value, freeze_priority, case_id`

### Dashboard
- New page **7_Freeze_Priority.py**: table of cases sorted by `case_stoppable_value`, a "freeze order" list of accounts, an `as_of` slider, and the freeze simulation panel.
- Home page KPI: "Total stoppable value (estimate)".
- Evaluation page: show how much of the planted fraud's value would be stoppable at various `as_of` times (earlier detection means more stoppable). Because we generated the fraud, the true amounts are known.

### Tests
- Frozen account with no later outflows gives `prevented_first_hop == 0`.
- Hand-built 4-hop chain: freezing hop 2 at the right time gives the exact expected amounts.
- `prevented_first_hop <= downstream_exposure` always.

---

## B. Money Replay (follow the rupee)

- New page **8_Money_Replay.py**.
- Pick a case (ring, chain, mule hub, structuring) from a dropdown.
- A time slider and a Play button reveal transactions in time order. Edges appear with amount labels. Node colour follows the band. Show a running counter: "₹ moved so far", "accounts touched", "time since first hop".
- Implement with Plotly animation frames (fallback: Streamlit slider that re-renders). Cap at about 60 nodes per case.
- Marks: a vertical "first alert time" line (when the detector would first have flagged this case) so judges see "we could have stopped it here". Compute from the earliest time at which the detection conditions were met (`first_flag_ts` on each `Detection.evidence`).
- Must work with the stub data from day one.

### Tests
- Frame count equals the number of distinct timestamps (or bucketed steps).
- The last frame shows all of the case's transactions.

---

## C. Peer-aware baseline

Goal: a busy merchant is compared with other merchants, a salary account with other salary accounts, and an individual with other individuals.

- New module `src/peers.py`: for each `account_type`, compute robust stats (median and IQR) of: unique senders, unique recipients, pass-through ratio, median dwell time, transactions per day, average amount.
- For each account compute `peer_percentile[feature]` (0-100) within its own type, and `peer_deviation` = how unusual it is for its type (use robust z-score, clipped to 0-1).
- Use it in two ways:
  1. **Guards:** if an account is normal for its type (for example high fan-in but typical for merchants), reduce fan-in strength.
  2. **Signal:** if an account is extreme even for its own type, add a `peer_anomaly` signal (weight 0.10 in scoring; rebalance other weights so they still sum to 1.0).
- Investigation page shows a small table: "Fan-in: 99th percentile among individuals, 40th among merchants."
- `account_type` is assumed known (KYC-declared). Note in README that inferring type from behaviour is future work.

### Tests
- A merchant with 400 unique payers and low forwarding gets a low `peer_deviation`.
- An individual with 400 unique payers and fast forwarding gets a high `peer_deviation`.

---

## D. Both-sides explanations

Every flagged account's explanation has two parts, generated by templates (no LLM):
1. **Why suspicious:** up to 3 sentences with numbers.
2. **Why it could still be innocent:** one sentence from whichever guard or peer comparison applies. If none applies, write "No innocent explanation found among the checks we run."

Output columns: `explanation_suspicious`, `explanation_innocent`. Keep `explanation` as the joined text for compatibility.

---

## E. Updated scoring weights

| Signal | Weight |
|---|---|
| cycle | 0.18 |
| passthrough | 0.18 |
| mule_hub / fan | 0.14 |
| layering_path | 0.14 |
| structuring | 0.08 |
| community | 0.08 |
| propagation | 0.10 |
| peer_anomaly | 0.10 |

(Sum = 1.00. Keep the corroboration rule: High needs two independent signals, or one signal with strength 0.9 or more.)

---

## F. Updated repo layout (additions only)

```
src/
  peers.py                 # peer baselines (feature C)
  freeze.py                # retained estimate, freeze priority, freeze simulation (feature A)
  replay.py                # builds animation frames for a case (feature B)
app/pages/
  7_Freeze_Priority.py
  8_Money_Replay.py
tests/
  test_peers.py
  test_freeze.py
  test_replay.py
```

## G. Updated acceptance criteria (add to section 16 of the spec)

- [ ] Freeze Priority page ranks cases by estimated stoppable rupees and the freeze simulation shows `prevented_first_hop` and `downstream_exposure` separately
- [ ] Money Replay plays at least one ring, one chain and one mule hub, with a "first alert" marker
- [ ] Peer percentiles are shown on the Investigation page, and merchants with high fan-in are not flagged High
- [ ] Every flagged account has both a "why suspicious" and a "why it could be innocent" line
- [ ] README states: all rupee figures are estimates on synthetic data

## H. PPT note (for later)
Slide wording for novelty: "Not just who is suspicious, but what to freeze first and how much is still stoppable, shown as a replay of the money trail." Do not quote accuracy or rupee figures until the Evaluation page produces them.
