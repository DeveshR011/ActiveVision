# VisA v5: a 252-source hold-out and a harm-penalised threshold rule

Pre-registered 2026-11-07, before any v5 classifier is trained, before the rule is
fitted, and before any v5 hold-out outcome exists. The project owner asked for a
larger confirmation of about 250 images and a design with margin on every gate.

## What this can and cannot establish

- It can establish the four v5 inspection checks on 252 held-out sources: gain over
  STOP, gain over a tuned cascade, harmful-action rate and source count.
- It cannot pass the research or deployment gates. `inspection_verdict` lists
  restoration harm reduction, restoration coverage, sequential-oracle headroom,
  category-held-out folds, test selective risk and test coverage as missing
  evidence. No VisA ledger contains them. Category-held-out folds also conflict with
  a rule that has one threshold per category. PPO and deployment stay blocked.
- No pre-registration can guarantee a pass. This design builds in margin; it does
  not choose its result.

## A. Hold-out population: 252 sources

The project has computed policy outcomes for 3,252 of the 10,821 VisA images: v1
development and calibration, re-split development and fresh, and the 120 confirmation
sources. Of the rest, 96 are anomalous (8 per category). Every one of them was a
training or validation image for a superseded v2 or v3 classifier. No policy outcome,
label-dependent score or design decision ever used them individually.

| per category | count | choice |
|---|---|---|
| anomalous | 8 | every never-scored anomaly |
| normal | 13 | the never-scored normals with the lowest `sha256("visa_supervised_v5_holdout:" + source_sha256)` |
| total | 21 | 252 across 12 categories, 38% anomalous |

`holdout_record.json` lists, from the repository's own plans and manifests, every
ledger checked and each source's earlier classifier role. It is a computed record,
not a custodian attestation.

## B. Classifiers: a new three-seed ensemble

Parent: the v3 plan. Development (540) is unchanged.

| split | per category |
|---|---|
| hold-out | the 21 above, removed from every split |
| classifier pool | parent train ∪ val, minus the hold-out, plus the 12 former-fresh anomalies with the lowest v5 rank |
| val | per class, the first `max(2, n // 5)` of the pool by v5 rank; train is the rest |
| development | unchanged: 30 normal and 15 anomalous |
| fitting ("calibration" split) | former fresh minus the 12 moved anomalies: 84 normal and 30 anomalous |

The classifiers get 42 anomalies per category, against 38 in v3: about 34 for
training and 8 for validation. Exposed images may train or validate a classifier.
Validation fits only temperatures, thresholds and the ensemble rule, never evidence.
Seeds 0, 1 and 2 are all trained fresh with the v3 member trainer and combination.
Outcomes are generated for development and fitting by the v3 ensemble generator:
540 + 1,368 = 1,908 sources.

## C. Baselines

The v3 grid, unchanged: 9 fixed actions, and 4,680 cascades of STOP then 1–3 actions
at 8 thresholds. It is tuned on the same 1,908 fitting sources as the rule, so the
cascade has the rule's data advantage too.

## D. Rule

The v4 rule form: take `resolution:128` when STOP confidence is below the threshold
for the state's category and severity, with thresholds from the v3 grid. Thresholds
are fitted on all 1,908 sources. The per-group objective adds a harm penalty:

    mean over the group's states of  expected_utility − λ × harmful_probability

Ties take the lower threshold.

### Choosing λ

The grid is λ ∈ {0, 0.5, 1, 2, 3}. For each λ, compute a 5-fold source-grouped
out-of-fold prediction, with thresholds fitted on training folds only. Two
quantities follow:

- **H(λ):** source-mean harm, reweighted to 50% anomalous. That is a worse mix than
  the hold-out's 38%.
- **G(λ):** source-mean gain over the tuned cascade, reweighted to 38% anomalous.

Choose the smallest λ with H(λ) ≤ 0.05 and G(λ) ≥ 0.015. If none qualifies, v5 ends
`DEVELOPMENT_NO_GO`: nothing is sealed and the hold-out stays unread.

The margins are deliberate. In v4, out-of-fold harm at a 50% mix was 8.6%, and
confirmation harm came in 2 points higher. Requiring 5% here leaves room for that
shift under the 10% limit. Requiring a gain of 0.015 gives three times the 0.005
margin.

Exploration on the v3 rows suggested λ = 1: H = 4.3%, and G = +0.025. That is a
pointer, not a commitment.

## E. Seal, confirmation and gate

The seal binds:

- the plan, the hold-out manifest, labels and record;
- all 36 members and 12 ensemble rules;
- the baselines, the rule and the λ selection record;
- the config, the protocol, and the hashes of every runner.

`confirm --authorize-confirmation` then works as before:

1. Reserve a `generation` attempt in `artifacts/voi_confirmation_attempts_v5`. The
   hold-out shares no source with the 120 earlier sources, so this is a first sealed
   evaluation.
2. Generate outcomes with the v3 generator. Degradation indices start after
   development plus fitting in each category (159).
3. Reserve an `evaluation` attempt.
4. Apply the rule once and run the v5 `go_no_go` checks through `inspection_verdict`.

| check | required |
|---|---|
| gain over STOP | ≥ 0.01 |
| gain over the tuned cascade | ≥ 0.005 |
| harmful-action rate | ≤ 0.10 |
| sources | ≥ 250 |

The confirmation is one-shot. A `NO_GO` is final for VisA.

## F. ETA

| step | estimate |
|---|---|
| code and tests | about 2 h |
| training 36 members (about 12.5 min each on the RTX 4050) | about 7.5 h, unattended |
| outcomes on 1,908 sources | about 20 min |
| tuning, choosing λ, fitting, sealing | about 15 min |
| confirmation on 252 sources | about 10 min, after the owner's approval |

## Development outcome (2026-11-07): `DEVELOPMENT_RULE_CHOSEN`, sealed

| λ | H(λ), harm at 50% | G(λ), gain over cascade at 38% | action rate |
|---|---|---|---|
| 0 | 0.064 | 0.022 | 47% |
| 0.5 | 0.051 | 0.022 | 39% |
| **1** | **0.040** | **0.0195** | 34% |
| 2 | 0.026 | 0.012 | 27% |
| 3 | 0.018 | 0.003 | 23% |

λ = 1 is the smallest λ that qualifies. In sample on the 1,908 fitting sources, which
is report-only, gain over STOP is 0.111, gain over the cascade 0.021, and harm 2.3%.
The seal is `artifacts/visa_confirmation_seal_v5.json`. Its 252 sources share none
with the 120 v4 confirmation sources. No hold-out outcome exists yet.

## Confirmation outcome (2026-11-07): `VISA_V5_CONFIRMATION_PASS`

The owner approved the run. Attempts 3 (generation) and 4 (evaluation) in
`artifacts/voi_confirmation_attempts_v5` are both `first_sealed_evaluation` under
seal `534b100a…`. The rule was applied once, with no refit and no retuning.

| check | result | required | 95% source bootstrap, not gated |
|---|---|---|---|
| gain over STOP | 0.081 | ≥ 0.01 | 0.044 to 0.120 |
| gain over the tuned cascade | +0.016 | ≥ 0.005 | −0.013 to +0.043 |
| harmful-action rate | 3.7% | ≤ 0.10 | |
| sources | 252 | ≥ 250 | |

Accuracy rose from 66.8% under STOP to 76.6%, and the rule acted in 33% of states.
The interval for gain over the cascade includes zero: the rule met the pre-registered
threshold, but 252 sources do not show it beats the cascade. Research and deployment
gates remain `BLOCKED_MISSING_EVIDENCE`, as section "What this can and cannot
establish" said they would. The record is `artifacts/visa_confirmation_v5_result.json`.
