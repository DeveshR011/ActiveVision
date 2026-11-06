# VisA joint policy v3: tuned baselines and sealed confirmation

Pre-registered 2026-11-06, after `outputs/visa_joint_v3_certified` passed fresh
certification and before any baseline is tuned or any confirmation outcome exists.
The project owner authorized building these stages; the one confirmation evaluation
needs a separate approval.

## Question

On the 120 reserved confirmation sources, does the certified v3 policy beat STOP and
a development-tuned cascade by the margins the v5 protocol already fixed?

## A. Development-tuned baselines

Tuning reads only the v3 development ledger: 540 sources, gate hardware profile
`resident`. Every value is a source-image mean of the per-state value, as in the
v5 paired comparison.

| baseline | value per state | search space | choice |
|---|---|---|---|
| fixed action `a` | `expected_utility` of `a` if affordable, else STOP | each of the 9 non-STOP actions | all 9 reported; the best is named |
| cascade | start at STOP; stop at the first stage with `after_confidence ≥ τ`; otherwise take the next action while the cumulative cost fits the budget; value = last stage's `expected_risk_reduction − 0.05 × cumulative cost` | STOP then an ordered sequence of 1–3 distinct non-STOP actions (585 sequences) × `τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0}`: 4,680 cascades | highest development value |

Ties break on lower mean cost, then fewer stages, then the action keys and `τ` in
order. The cascade grid contains each fixed action (one stage, `τ = 1.0`, apart from
states already at confidence 1), so the tuned cascade is at least about as strong
as the best fixed action on development.

The selected settings are written to `configs/visa_confirmation_baselines_v3.json`
with `uses_confirmation_outcomes_for_selection: false` and the development ledger
hash. The cascade is tuned in-sample on 540 sources, like the policy it is compared
with.

Report only: the tuned baselines are also scored on the 1,512 fresh sources, which
this policy has already used. Those numbers do not change any setting or rule.

## B. Seal

Before any confirmation outcome exists, the seal binds:

- the certified bundle (`CALIBRATION_PASS`) and its verdict and release hashes;
- the v3 plan, all 36 ensemble members and the 12 ensemble rules;
- the 120-source manifest with every image hash checked, the exposure record, and the
  labels file;
- the baseline JSON, the classifier config and the v5 protocol.

A changed seal needs a new versioned filename.

## C. Confirmation outcomes and evaluation

One command, run only with `--authorize-confirmation`:

1. Reserve a `generation` attempt in `artifacts/voi_confirmation_attempts_v5`, the
   shared exposure registry, before labels or outcomes are read.
2. Generate ensemble outcomes for the 120 sources at severities 0, 2 and 4: the
   frozen members and rules, no fitting. The degradation index of a confirmation
   source is 171 (development + fresh in its category) plus its position in
   confirmation-id order.
3. Reserve an `evaluation` attempt. It is a first sealed evaluation only when no
   earlier attempt evaluated these sources or used another seal.
4. Apply the certified policy once, then score STOP, every fixed action and the tuned
   cascade on the same states.

## D. Gate

The checks and thresholds are those in `configs/voi_protocol_v5.yaml` `go_no_go`,
applied by `verdict_v5.inspection_verdict`:

| check | required |
|---|---|
| gain over STOP | ≥ 0.01 |
| gain over the tuned cascade | ≥ 0.005 |
| policy harmful-action rate (source mean) | ≤ 0.10 |
| confirmation sources | ≥ 120 |

All four pass: inspection `PASS`. Otherwise `NO_GO`. The 120-source values are
measured means, not risk bounds. Source-bootstrap 95% intervals (2,000 draws, seed
20261106) are reported, but they are not gates.

Research and deployment stay blocked: the verdict lists restoration, sequential-oracle,
category-held-out and test-risk evidence as missing. PPO stays blocked.

## E. Interpretation

| result | meaning |
|---|---|
| `PASS`, first sealed | the certified policy beats STOP and a tuned cascade on untouched held-out VisA images |
| `NO_GO` | the certificate holds, but the policy is not better than a tuned cascade by the fixed margin |
| corrective | the result cannot be called a first sealed evaluation |

There is no second confirmation on these 120 sources. With 120 sources, a real
advantage smaller than about 0.01 may not show.

## Tuning result (2026-11-06, before sealing)

Tuned from commit `7292838` on development only, and recorded in
`configs/visa_confirmation_baselines_v3.json`. The tuned cascade is STOP, then
`resolution:128` at confidence 0.95. The best fixed action is `resolution:128`.

| source-mean value | development (in-sample) | fresh 1,512 (report only) |
|---|---|---|
| certified policy | 0.057 | 0.024 |
| tuned cascade | 0.107 | 0.115 |
| always `resolution:128` | 0.102 | 0.109 |
| gain over the cascade (needs ≥ 0.005) | −0.050 | −0.091 |
| policy harm / cascade harm | 0.002 / 0.093 | 0.010 / 0.100 |
| accuracy: STOP / policy / cascade | 0.672 / — / 0.825 | 0.665 / 0.702 / 0.826 |

The certified policy is much safer than the cascade, but it gains only about a fifth
as much. On 1,512 fresh sources it misses the cascade margin by 0.096. The 120-source
confirmation would almost certainly end `NO_GO`. Whether to spend it is the owner's call.

## Close-out (2026-11-06)

The owner chose not to run the confirmation. Nothing was sealed, no exposure attempt
was reserved, and no confirmation label or outcome was read. The 120 sources remain
a first sealed population for a future, newly pre-registered design. The VisA result:
the certified policy is safe (harm 1.0% on the fresh images) but does not beat a
tuned cascade, so the joint-policy approach does not meet its research claim here.
