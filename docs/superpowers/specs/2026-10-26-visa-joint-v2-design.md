# VisA joint policy v2: certification-aware development selection

## Purpose

The VisA joint policy v1 ended `CALIBRATION_NO_GO`. Its fresh calibration
measured a 0.104 gain and a 0.089 policy-harm upper bound, both passing. It
failed only the active-harm bound: 0.145 against a 0.10 limit, although the
observed active harm was 7.3%.

v2 asks one question using development data only: **can we lower active-action
harm and keep gain at or above 0.01, under a certificate a fresh population
can actually pass?**

v2 never reads `calibration_ledger.csv`, `outcomes_calibration_*`, the v1
`selected.csv` or the 120 confirmation sources. The v1 verdict figures above
are already published aggregates, and they motivate the design only.

## Diagnosis from development data

The v1 development screen was re-run to recover source-level out-of-fold
outcomes. It used the same 540 sources, 3 grouped folds and the
`RankerConfig(31, 1.0)` heads. No calibration rows were read. Three findings
drive the design.

### 1. The v1 certificate cannot pass at any realistic sample size

v1 bounds policy harm and action rate separately with Hoeffding, then divides
the two bounds. The ratio inflates both radii. Here is the projected
active-harm bound for the best v1 grid cells, assuming fresh data looks like
development:

| margin | cap | gain | active harm | bound @1,080 | @1,500 | @3,000 |
|---|---|---|---|---|---|---|
| 0.00 | 0.05 | 0.062 | 4.9% | 0.176 | 0.155 | 0.122 |
| 0.00 | 0.10 | 0.097 | 6.4% | 0.146 | 0.133 | 0.112 |
| 0.00 | 0.20 (v1 choice) | 0.107 | 8.1% | 0.155 | 0.143 | 0.124 |

No cell reaches 0.10 even at 3,000 sources. The v1 calibration outcome was
fixed by the certificate's design, not by bad luck. Lowering harm alone
cannot fix it.

### 2. v1 selected the cell least likely to certify

v1 maximised development gain subject to a point-estimate active harm of
at most 10%. That chose cap 0.20, which sits close to the limit. The
selector ignored the certification slack. The utility-margin v2 experiment
fixed the same mismatch in the MVTec pipeline.

### 3. Harm is predictable and concentrated

Among v1-chosen actions (out of fold):

| slice | realised harm |
|---|---|
| CROP vs SET_RESOLUTION | 11.6% vs 7.0% |
| severity 0 / 2 / 4 | 6.3% / 7.4% / 10.3% |
| predicted harm ≤0.025 vs 0.1–0.2 | 4.3% vs 15.7% |
| lowest vs highest predicted-utility quartile | 2.7% vs 12.6% |
| anomalous vs normal source (diagnostic only) | 15.5% vs 4.3% |

The harm head ranks risk usefully. The largest predicted gains are also the
riskiest. A hard harm cap ignores that trade-off, but a penalised score
can use it. Labels are target-only and are never used by the rule.

## Design

### A. Certificate v2: a single bound on excess active harm

For each fresh source `i`, compute the source-mean harm `h_i` and the
source-mean action indicator `a_i`. With `τ = 0.10`, define:

```text
Z_i = h_i - τ · a_i          Z_i ∈ [-τ, 1]
mean(Z) < 0  ⇔  mean(h) / mean(a) < τ
```

This is the same estimand as v1's `active_source_weighted_harm`. It needs one
one-sided bound instead of a ratio of two bounds.

| check | statistic | confidence |
|---|---|---|
| active harm | Maurer–Pontil empirical-Bernstein upper bound on `mean(Z)` < 0 | δ = 0.025 |
| policy harm | the same bound on `mean(h)` ≤ 0.10 | δ = 0.025 |
| gain | observed paired gain ≥ 0.01 (descriptive, as in v1) | — |

The union over both checks keeps total δ at 0.05. A strictly negative bound
on `mean(Z)` implies a positive action rate. The certificate keeps v1's other
properties: no refit, no threshold search, and source-image units with seed
and severity copies averaged within each source.

Empirical Bernstein uses the observed variance. Most sources have zero
harm, so its bound is far tighter than Hoeffding on the range. Chernoff-KL
(`kl_risk.kl_upper`) on rescaled `Z` is recorded as a secondary,
non-gating statistic. On development data it was looser than empirical
Bernstein for every leading cell.

The certificate assumes the fresh sources are independent and exchangeable
with the target population. It does not cover external shift.

### B. Pre-registered search space (development only)

The new design file `configs/voi_joint_v2.json` freezes the grid before any
v2 fit:

| axis | values | reason |
|---|---|---|
| utility margin | 0, 0.05, 0.10 | v1 cells above 0.10 never cleared gain once certified |
| predicted-harm cap | 0.025, 0.05, 0.10 | 0.20 removed: projected pass probability ≤ 4% |
| harm penalty λ | 0, 1, 2 | rule: act on argmax of `score − λ·harm_pred − margin` > 0 |
| action set | all, SET_RESOLUTION only | CROP carries most active harm |

That makes 54 cells. λ = 0 with all actions reproduces the v1 rule, so v1
stays the in-grid baseline. The heads, features and `RankerConfig(31, 1.0)`
do not change, and category identity stays excluded. STOP still scores exactly
zero and is always the fallback.

The penalised rule lives in a new module, `decision/joint_policy_v2.py`. v1
bundles hash `joint_policy.py` and the other modules listed in
`voi_joint_lifecycle.implementation_hashes`, so v2 modifies none of them and
v1 bundles keep loading.

### C. Certification-aware selection

The new module `experiments/voi_joint_v2.py` does the following:

1. It produces out-of-fold scores and harms with 5 grouped folds over the 540
   development sources.
2. For each cell, it computes source-level `(h_i, a_i, g_i)` and draws 2,000
   seeded source bootstraps at the pre-declared fresh size `N_plan`.
3. In each draw it applies certificate A exactly. The cell's **pass
   probability** `P` is the fraction of draws that pass.
4. A cell is eligible when `P ≥ 0.80`.
5. It chooses the eligible cell with the highest observed gain. Ties go to
   the lower active harm, then the larger margin.
6. It also records `N80`, the smallest N in {1,080, 1,500, 2,000, 3,000}
   where the cell reaches `P ≥ 0.80`.

**Winner's-curse guard.** Development scores the same data it selects on. The
module therefore also runs the grid choice inside an outer 5-fold source
split. It selects on 4/5 of the sources and measures `P` for the chosen cell
on the held-out fifth. The guard reuses the step-1 out-of-fold predictions and
nests only the grid choice; the heads are not refit per outer fold. The procedure-level mean `P` must be
at least 0.60, or the result is `DEVELOPMENT_NO_GO`. Outer folds are for
reporting and gating only. They never choose the cell.

### Outputs and status

| status | meaning |
|---|---|
| `DEVELOPMENT_NO_GO` | no cell is eligible, or the guard fails. No model is exported. |
| `DEVELOPMENT_POLICY_FROZEN` | the model, contract, selection, certificate and `N_plan` are hash-bound. |

These go in a new directory, `outputs/visa_joint_v2`, created with
`require_new`. The contract records `calibration_outcomes_used: 0` and
`confirmation_rows_used: 0`, and leaves the PPO, deployment and
confirmation flags false.

### Expected result (pre-registration sanity check, not a claim)

The v1-grid diagnostics show only one cell with a credible pass
probability: margin 0, cap 0.05. Its numbers:

| quantity | value |
|---|---|
| gain | 0.062 |
| active harm | 4.9% |
| `P` at 1,080 / 1,500 sources | 0.65 / 0.975 |

The gain is about 6× the 0.01 floor. Cells with higher gain fail the bound.
The v2 axes (λ, resolution-only) may add better cells. They may also add none,
and in that case the result stays NO_GO.

## Fresh population: an open decision

The VisA plan already allocates all 10,821 images:

| use | images |
|---|---|
| classifier train | 7,267 |
| classifier validation | 1,814 |
| development | 540 |
| exposed v1 calibration | 1,080 |
| confirmation | 120 |

No untouched image remains for the current classifiers. Fresh certification
of any v2 policy therefore needs one of these options:

1. **Classifier-validation pool, existing classifiers.** It needs no
   retraining, but has two drawbacks. These images chose checkpoints and fit
   temperature/threshold, so outcomes are optimistic. And only 120 of the 1,814
   are anomalous: 6.6% prevalence against 33% in development. Anomalous sources
   carry about 3.6× the harm, so a pass here would certify a different,
   easier population.
2. **Re-split v2 with retrained classifiers.** Reserve about 1,500 fresh
   sources from train/validation at 2:1 normal to anomalous (500 anomalies).
   Train/validation hold only 600 anomalies. To keep classifier training
   viable, the exposed v1 calibration images (360 anomalous) would have to
   become **classifier training data only**. They would never count as
   evidence. Development outcomes must also be regenerated under the new
   classifiers. The frozen v2 *method* is then re-executed on the new
   development ledger before collection.
3. **Stop at development.** Report the v2 development verdict and the
   certificate analysis as the result.

Option 2 is the only one that tests the development population's prevalence
with a passable N. It relaxes the "do not touch v1 calibration" rule from
"never use" to "never use as evidence". That is the project owner's call.
`N_plan` defaults to 1,500 and must be fixed in `configs/voi_joint_v2.json`
before the development run, because selection depends on it.

## Non-goals

v2 does not do any of the following:

- certify anything
- modify any v1 artifact or lock
- evaluate confirmation
- tune baselines
- launch PPO

A development freeze is not evidence of safety. Only a single fresh collection
under the frozen certificate can produce `CALIBRATION_PASS`. Confirmation
then still requires the sealed baselines and its own gate.

## Implementation checklist

1. `configs/voi_joint_v2.json`: the grid, `N_plan`, `P ≥ 0.80`, the guard
   ≥ 0.60, the bootstrap seed and count, and τ/δ. The loader rejects relaxed
   targets.
2. `decision/eb_risk.py`: the Maurer–Pontil one-sided bound, with tests
   against a closed-form case and a coverage simulation.
3. `decision/joint_policy_v2.py`: a new `PenalisedJointPolicy` with an
   action-set filter. No v1-hashed module changes.
4. `experiments/voi_joint_v2.py`: `fit-freeze` only. It reuses
   `verified_ledger(plan, "development")` and refuses any other split.
5. Tests:
   - the development split is enforced
   - certificate A is equivalent to the ratio estimand
   - the v1 cell is reproduced when λ = 0 with all actions
   - the guard blocks a fabricated over-fit grid
   - `require_new` refuses an existing output directory
6. Docs: add a v2 section to `VOI_VISA_WORKFLOW.md` and refresh `RESUME.md`.

## Implementation status (reviewed 2026-11-05)

The first freeze at `outputs/visa_joint_v2` predates the fixes below and no longer
loads, because they edit a hash-bound module. None of them changes the selection
logic or seeds. The re-freeze at `outputs/visa_joint_v2_1` reproduced every candidate
metric and guard fold, and its model behaves identically on the development rows.

| Design says | The first freeze | Now |
|---|---|---|
| The contract records usage counts and false PPO and deployment flags | Held only `confirmation_authorized` | Recorded |
| Chernoff-KL is recorded as a secondary statistic | Not implemented | `certify` records it without gating, and selection stores a descriptive certificate per cell |
| Plan, development ledger and design are hash-bound | Recorded, not re-checked | `load_frozen` re-checks all three |
| `N80` is the smallest passing size | First passing size in config order | Smallest, whatever the order |

The certificate's fresh-data caller is `experiments/voi_joint_v2_certify.py`. It has
never run, because the re-split below produced no policy to certify.

The guard passed at 0.607 with bimodal folds, as `RESUME.md` describes. That
satisfies the pre-registered rule, but it is weak evidence of a stable selection.
The rule stays on the mean, because tightening it after seeing this result would
change a pre-registered gate. New runs also report the lowest fold, the folds at
the pass threshold, and the folds choosing the final cell.

## Re-split outcome (2026-11-05)

The project owner chose option 2 above. `experiments/visa_resplit.py` reserved 1,512
fresh sources (1,008 normal, 504 anomalous), and every classifier was retrained at
clean commit `6b6c5c1`. Each category's classifier training set now holds 31 anomalies
instead of 40, and its validation set holds 7 instead of 10. Of the 31, 30 are exposed
v1 calibration images, used for training only. The frozen v2 method was then
re-executed unchanged on the regenerated development ledger.

**Result: `DEVELOPMENT_NO_GO`.** 0 of 54 cells were eligible, the best pass probability
was 0.069, and the guard scored 0.0. No model was exported. No fresh-image outcome
was generated, so that population remains unspent.

| cell (margin, cap, λ, actions) | ledger | gain | active harm | action rate | `P` @1,500 | `P` @3,000 |
|---|---|---|---|---|---|---|
| 0.05, 0.05, 0, all (the `outputs/visa_joint_v2_1` choice) | v1 classifiers | 0.047 | 4.3% | 27% | 0.94 | 1.00 |
| | re-split | 0.026 | 7.5% | 21% | 0.00 | 0.06 |
| 0, 0.05, 0, all | v1 classifiers | 0.044 | 4.3% | 33% | 1.00 | 1.00 |
| | re-split | 0.022 | 6.8% | 29% | 0.03 | 0.80 |
| 0, 0.10, 0, resolution only (highest re-split `P`) | v1 classifiers | 0.087 | 6.6% | 51% | 0.50 | 0.99 |
| | re-split | 0.042 | 7.5% | 47% | 0.07 | 0.72 |

Twenty-seven cells still have gain at least 0.01 with active harm below 10% as point
estimates, so the failure is the certificate's margin at the available sample size. A
larger collection cannot close that gap: train and validation held only 600 anomalies,
which caps a 2:1 population at 1,800 sources even with none left for those splits.

Mean final classifier validation AUROC fell from 0.925 to 0.904. That comparison uses
different validation sets, a small anomaly count and one seed. The change is consistent
with fewer training anomalies, but this experiment does not establish that as the cause.

The project owner accepted this as the VisA result on 2026-11-05.

The earlier `outputs/visa_joint_v2_1` policy cannot use these images: its classifiers
trained or validated on them. Any further attempt needs a new design, pre-registered
before it reads the fresh images, and a new frozen method must not be tuned toward
this result while being reported as the same pre-registered selection.
