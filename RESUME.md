# Resume: post-VOI safety-gate boundary

## Current boundary: 3CAD g5 confirmed and g6 sealed; MPDD stopped twice (2026-11-25)

**3CAD g5 passed all eleven checks of the v5 gate on its sealed hold-out.** g3 to g5
train each category's looks on clean images only and put a restorer in front of them.
A small recogniser names the capture condition, and a table maps it to a restoration,
a second-look mode and a confidence bound.
- **g3.** Sealed, never confirmed. A calibration forecast put the chance of seven
  passing category folds near 0.02, and the owner kept the hold-out unread.
- **g4.** Sealed, then retired when g5 was sealed. Its calibration screen passed, with
  restoration harm reduction at 0.260 against 0.25.
- **g5.** g4 with the learned look fused with STOP's look when unsure. The owner
  authorized one confirmation on 2026-11-09, the first read of the 1,050-source
  hold-out. Gain over the cascade was 0.037 (95% bootstrap 0.026 to 0.049). All 7
  category folds passed, the lowest at 0.014. Selective risk was 0.085 at 0.735
  coverage. Narrow margins: the Copper_Stator fold passed by 0.004, and selective risk
  by 0.015.
- **g6** (2026-11-18). It keeps g5 and gives NORMAL and ANOMALOUS calls their own review
  thresholds. They were fitted once on g4's calibration ledger, `t_N` = 0.09 and `t_A` =
  0.41, and sealed. In sample, 7.5% of anomalous captures pass automatically, against
  g5's 12.6%, at 0.677 coverage. It needs new labelled 3CAD-like data to be tested.

**MPDD stopped in development twice, and a third design is not recommended.**
- **MPDD g5** (2026-11-18) refitted g5's looks, recogniser, shifts and table on MPDD,
  and ended `DEVELOPMENT_NO_GO`. STOP's look was right on 83.5% of development states,
  but nothing on g5's menu beat it under low light. All six category folds were
  negative, and five of nine development rules failed.
- **A third design** was checked against the development records on 2026-11-25. In
  `bracket_black`, STOP's look calls none of 228 development captures anomalous under
  any condition, so no restoration can gain there, and every category fold must. In
  4,000 simulated hold-outs with a perfect low-light restorer, the six folds never all
  passed. The recommendation is to keep MPDD's 149 calibration and 297 hold-out sources
  unread.

Records: `artifacts/cad3_g5_confirmation_result.json`,
`artifacts/deploy_parity_cad3_g5.json`, `artifacts/mpdd_g5_development_result.json`,
`artifacts/exploration/mpdd_third_design_bounds.json`, and the designs with their dated
results in `docs/superpowers/specs/`. `REPORT.md` has the full account.

## Earlier boundary: 3CAD g1 and g2 stopped in development (2026-11-08)

**Both pre-registered attempts on 3CAD ended `DEVELOPMENT_NO_GO`.** 3CAD is a
dataset of aluminium, copper and iron parts this project had never read. The attempts
used seven of its eight categories: 1,260 development sources (13,860 states), 840
calibration sources and 1,050 hold-out sources.

- **g1.** Restoration-aware 128 px classifiers, a restore-first gate, and
  re-inspection at 256 px. The 256 px look fixed 7.0% of states and broke 5.9%, so
  the policy never re-inspected. Gain over the cascade was at best −0.0007, against
  +0.015 required. Held-out gain was negative in five of seven categories.
- **g2.** Adds a dedicated 512 px second look and a learned re-inspection gate. The
  second look lifts development accuracy from 80.3% to 90.3%, and Copper_Stator from
  54.9% to 88.8%. But a plain confidence cascade captures the gain: +0.074 over STOP,
  against +0.035 to +0.049 for the policy.
- **Restoration in both.** Of the states the gate restored, classical restoration
  fixed 3.3–3.7% and broke 2.5–3.0%. It added nothing once a second look was
  available.

**Report-only upper bounds** (`artifacts/exploration/g2_development_bounds.json`) are
in-sample on spent data, so they flatter the design. Even so:
- a cascade with per-category thresholds beats the global one by only +0.0034,
  against +0.005 required;
- Aluminum_Ipad reaches +0.0061, against 0.01 required.

With these looks and classical restoration, v5 cannot pass on 3CAD. As
pre-registered, nothing is sealed, and the calibration and hold-out pools stay
unread. Records: `artifacts/cad3_g1_development_result.json` and
`artifacts/cad3_g2_development_result.json`. Read the
[g1 design](docs/superpowers/specs/2026-11-07-cad3-g1-design.md) and the
[g2 design](docs/superpowers/specs/2026-11-07-cad3-g2-design.md).

## Earlier boundary: MPDD m1 stopped in development (2026-11-07)

**MPDD m1 ended `DEVELOPMENT_NO_GO`.** m1 was pre-registered on MPDD, six metal-part
categories this project had never read, to measure every research and deployment
check rather than mark it missing. On 285 development sources (3,135 states), no λ
met the development rules:
- **Cascade.** Gain over the cascade at the hold-out's 28.3% anomalous mix was
  −0.0004 to −0.0068, against +0.015 required.
- **Restoration.** The restore-first gate's picks did not pay: of the states it
  restored, it fixed 4–6% and broke 3–6%.
- **Category folds.** At every λ, held-out gain was negative in four or five of six
  categories.

The per-category ResNet-18s are weak: STOP is right on 71.8% of states and finds
40.7% of anomalies. Re-inspection at 128 px adds 2.7 points, which is less than its
cost, so the cascade never re-inspects. CLAHE and the default classical variant
lower accuracy. As pre-registered, nothing is sealed, no calibration outcome exists,
and the 297 hold-out sources stay unread.

Before the outcome was read, a checkout's line-ending rewrite was undone, and
`.gitattributes` now pins line endings. Records:
`artifacts/mpdd_m1_development_result.json` and
`artifacts/mpdd_m1_contract_amendment.json`. Read the
[m1 design](docs/superpowers/specs/2026-11-07-mpdd-m1-design.md).

## Earlier boundary: VisA v5 passed its sealed confirmation; restoration r1 stopped in development (2026-11-07)

**VisA v5 passed all four inspection checks on its sealed confirmation.** v5
retrained a three-seed ensemble without 252 never-scored sources (8 anomalous and
13 normal per category). It then fitted the pre-registered threshold rule on 1,908
other sources, choosing penalty λ = 1 out of fold, and sealed it. The owner
approved the one-shot run. It was a first sealed evaluation of these sources
(`artifacts/visa_confirmation_v5_result.json`).

| check | result | required |
|---|---|---|
| gain over STOP | 0.081 | ≥ 0.01 |
| gain over the tuned cascade | +0.016 | ≥ 0.005 |
| harmful-action rate | 3.7% | ≤ 10% |
| sources | 252 | ≥ 250 |

Accuracy rose from 66.8% under STOP to 76.6%. Read the result with three limits:
- **Bootstrap intervals were reported, not gated.** The 95% source bootstrap for
  gain over the cascade is [−0.013, +0.043], which includes zero. So 252 sources do
  not establish that the rule beats the cascade, only that it met the pre-registered
  threshold. Gain over STOP, [0.044, 0.120], excludes zero.
- **This is VisA's second sealed confirmation.** v4 failed its own 120 sources on
  harm, and v5 was designed after that failure. The two populations share no source.
- **Scope is held-out VisA, not transfer to an unseen dataset.** The research and
  deployment gates stay `BLOCKED_MISSING_EVIDENCE`: restoration, sequential headroom,
  category-held-out folds and selective risk are missing. PPO, deployment and
  publication claims are not authorized.

Read the [v5 design](docs/superpowers/specs/2026-11-07-visa-v5-holdout-design.md).

**Restoration r1 ended `DEVELOPMENT_NO_GO`.** Every λ in its grid kept gated harm
under 4% and cut harm against ungated restoration by up to 60%. None reached the
pre-registered gain of 0.015 over STOP at the hold-out's 26.7% anomalous mix; the
best was 0.008 at λ = 3. Classical restoration raised accuracy from 74.5% to about
77%, but at a 0.058 utility charge per restoration the price took most of that gain.
Real-ESRGAN was chosen in at most 1 of 6,600 states. As pre-registered, nothing
is sealed, the 300 hold-out sources stay unread, and the descriptive diffusion arm
does not run. Details are in `artifacts/restoration_r1_development_result.json`.

## Earlier boundary: v4 confirmation failed on harm (2026-11-06)

**VisA is finished, and the research goal is not met.** The last untouched population,
120 sealed confirmation sources, was spent on the pre-registered v4 rule, with one
re-check threshold per category and severity. It was a first sealed evaluation.
- Passed: gain over STOP 0.055, and gain over the tuned global cascade +0.026 against
  ≥ 0.005.
- Failed: harm 10.56% against the 10% limit, so the verdict is `NO_GO`.

The cascade's harm on the same sources was 13.6%. No untouched VisA images remain,
and there is no second confirmation. PPO and deployment remain unauthorized.
Restoration, sequential and category-held-out evidence would be missing even on a
pass. Read the [v4 design](docs/superpowers/specs/2026-11-06-visa-v4-threshold-policy-design.md)
first.

| Stage | State | Evidence |
|---|---|---|
| VisA classifiers and development outcomes, v1 split | complete | `outputs/visa_experiment_v1` |
| Joint policy v1 | `CALIBRATION_NO_GO` | gain 0.104, policy-harm bound 0.089, active-harm bound 0.145 against 0.10 |
| Confirmation preparation | sealed, not evaluated | `outputs/visa_confirmation_preparation_v1.json`, untuned baselines |
| Joint policy v2, v1 classifiers | `DEVELOPMENT_POLICY_FROZEN`, no usable fresh population | `outputs/visa_joint_v2_1`, development data only |
| Re-split classifiers and development outcomes | complete, clean provenance at `6b6c5c1` | `outputs/visa_experiment_v2` |
| Joint policy v2, re-split classifiers | `DEVELOPMENT_NO_GO` | `outputs/visa_joint_v2_resplit`: 0 of 54 cells eligible, best pass probability 0.069, guard 0.0 |
| Three-seed ensemble classifiers and development outcomes (v3) | complete, clean provenance at `6984d40` | `outputs/visa_experiment_v3` |
| Joint policy v3, ensemble classifiers | `DEVELOPMENT_POLICY_FROZEN` | `outputs/visa_joint_v3`: gain 0.026, active harm 2.5%, guard 0.619 against 0.60 |
| Joint policy v3, fresh certification | **`CALIBRATION_PASS`** | `outputs/visa_joint_v3_certified`: 1,512 fresh sources, gain 0.024, policy-harm bound 0.021, excess active-harm bound −0.011 |
| Development-tuned baselines (v3) | complete | `configs/visa_confirmation_baselines_v3.json`: cascade STOP → `resolution:128` at 0.95 |
| Confirmation evaluation adapter (v3 policy) | built and tested, not run | `visa_joint_confirmation`; the v3 policy trailed the cascade on fresh images |
| v4 threshold rule | fitted on 2,052 used sources, sealed | `outputs/visa_policy_v4`, `outputs/visa_confirmation_seal_v4.json` |
| v4 sealed confirmation, 120 sources | **`NO_GO`**, first sealed | `artifacts/visa_confirmation_v4_result.json`: gain over cascade +0.026 (pass), harm 10.56% against 10% (fail) |
| v5 ensemble retrained without a 252-source hold-out, outcomes on 1,908 fitting sources | complete | `outputs/visa_experiment_v5`: 82,080 fitting rows from 1,368 sources, plus 540 development sources |
| v5 harm-penalised threshold rule | `DEVELOPMENT_RULE_CHOSEN`, sealed | `artifacts/visa_v5_development_result.json`: λ = 1, out-of-fold harm 4.0% at 50% anomalous, gain over cascade +0.0195 at 38% |
| v5 sealed confirmation, 252 sources | **`VISA_V5_CONFIRMATION_PASS`**, first sealed | `artifacts/visa_confirmation_v5_result.json`: gain over cascade +0.016 (95% bootstrap −0.013 to +0.043), harm 3.7% |
| Restoration r1, 10 unused MVTec categories | **`DEVELOPMENT_NO_GO`**, not sealed | `artifacts/restoration_r1_development_result.json`: best gain at the hold-out mix 0.008 against 0.015; the 300 hold-out sources stay unread ([r1 design](docs/superpowers/specs/2026-11-06-mvtec-restoration-r1-design.md)) |
| MPDD m1, 6 new categories, restore-first gate and exact review bound | **`DEVELOPMENT_NO_GO`**, not sealed | `artifacts/mpdd_m1_development_result.json`: best gain over the cascade −0.0004 against +0.015; held-out gain negative in 4 or 5 of 6 categories; the 297 hold-out sources stay unread ([m1 design](docs/superpowers/specs/2026-11-07-mpdd-m1-design.md)) |
| 3CAD g1, 7 new categories, restoration-aware classifiers, 128 then 256 px | **`DEVELOPMENT_NO_GO`**, not sealed | `artifacts/cad3_g1_development_result.json`: best gain over the cascade −0.0007 against +0.015; the policy never re-inspected; held-out gain negative in 5 of 7 categories; the 1,050 hold-out sources stay unread ([g1 design](docs/superpowers/specs/2026-11-07-cad3-g1-design.md)) |
| 3CAD g2, a 512 px second look and a learned re-inspection gate | **`DEVELOPMENT_NO_GO`**, not sealed | `artifacts/cad3_g2_development_result.json`: accuracy 80.3% to 90.3%, but the cascade gains +0.074 and the policy −0.025 to −0.040 against it; in-sample bounds show v5 out of reach on 3CAD (`artifacts/exploration/g2_development_bounds.json`); the hold-out stays unread ([g2 design](docs/superpowers/specs/2026-11-07-cad3-g2-design.md)) |
| 3CAD g3, clean-trained looks behind a recognised-condition restoration table | sealed, never confirmed | development passed; a calibration forecast put seven passing folds near 0.02, and the owner kept the hold-out unread (`artifacts/exploration/g3_calibration_forecast.json`, [g3 design](docs/superpowers/specs/2026-11-08-cad3-g3-design.md)) |
| 3CAD g4, g3 on clean, low-light and blurred captures | sealed, retired | calibration screen passed, harm reduction 0.260 against 0.25; retired when g5 was sealed ([g4 design](docs/superpowers/specs/2026-11-09-cad3-g4-design.md)) |
| 3CAD g5, g4 with the learned look fused with STOP's when unsure | **passed all eleven checks**, first sealed read of the 1,050-source hold-out | `artifacts/cad3_g5_confirmation_result.json`: gain over the cascade 0.037 (95% bootstrap 0.026 to 0.049), 7 of 7 folds, selective risk 0.085 at 0.735 coverage; deployment parity in `artifacts/deploy_parity_cad3_g5.json` ([g5 design](docs/superpowers/specs/2026-11-09-cad3-g5-design.md)) |
| 3CAD g6, separate review thresholds for NORMAL and ANOMALOUS calls | fitted and sealed, not confirmed | `t_N` = 0.09, `t_A` = 0.41 on g4's calibration ledger; in sample, escape rate 0.075 against g5's 0.126 at 0.677 coverage; needs new labelled data ([g6 design](docs/superpowers/specs/2026-11-17-cad3-g6-design.md)) |
| MPDD g5, g5's design refitted on MPDD | **`DEVELOPMENT_NO_GO`**, not sealed | `artifacts/mpdd_g5_development_result.json`: gain over STOP −0.006; all six folds negative; 5 of 9 rules failed; calibration and hold-out stay unread ([MPDD g5 design](docs/superpowers/specs/2026-11-18-mpdd-g5-design.md)) |
| MPDD, a third design | not pursued | `artifacts/exploration/mpdd_third_design_bounds.json`: in `bracket_black` no restoration can gain; the six folds never all passed in 4,000 simulated hold-outs ([recommendation](docs/superpowers/specs/2026-11-25-mpdd-third-design-recommendation.md)) |

Commit hashes changed on 2026-11-07, when Claude co-author trailers were removed from
history. Trees, authors and dates are unchanged. Hashes above are the new ones. Run
provenance under `outputs/` (for example `training_provenance.json`) still records the
old hashes; [the hash map](artifacts/commit_hash_map_2026-11-07.json) translates them.
MPDD g5's three commits were rebased onto master on 2026-11-25, before they were
pushed. [A second map](artifacts/commit_hash_map_2026-11-25.json) translates the hashes
its records name.

On the re-split ledger, the cell frozen in `outputs/visa_joint_v2_1` falls from gain
0.047 and active harm 4.3% to gain 0.026 and active harm 7.5%. Mean final classifier
validation AUROC is 0.904 against 0.925 for v1, measured on different validation
sets. No later collect stage should run against this result: a retry on the fresh
images would need a new design, pre-registered before it sees them.

The `outputs/visa_joint_v2_1` policy cannot use those images instead. Its classifiers
trained or validated on them, so their outcomes would not be fresh for that policy.

Earlier v2 records:

- That frozen cell is margin 0.05, predicted-harm cap 0.05, penalty 0, all actions.
  Its development scores are selection scores, not safety evidence. Only 5 of 54
  cells were eligible, and the winner's-curse guard passed narrowly at 0.607 against
  0.60, with bimodal folds and no outer fold choosing the final cell.
- The original `outputs/visa_joint_v2` predates the 2026-11-05 edits to
  `voi_joint_v2.py` and refuses to load; keep it as the record of that run. The
  re-freeze reproduced all 54 candidate metrics and every guard fold, and its model
  gives identical predictions and selections on all 16,200 development rows. The
  `model.joblib` hashes differ, so only the new bundle's hash is valid.
- A frozen bundle hash-binds `voi_joint_v2.py`, `eb_risk.py`, `kl_risk.py`,
  `joint_policy_v2.py` and their dependencies. Editing any of them makes it refuse
  to load, and `test_local_frozen_bundle_still_matches_this_source` fails. Add new
  behavior in a new module, or re-freeze to a new directory.
- The v1 calibration population is exposed, and `collect` locks reject policy
  substitution. Do not reuse it as evidence for v2.
- Known gaps against the design are listed in its "Implementation status" section.
- `outputs/visa_joint_restored_v1` was restored before the permission fix and may
  be unreadable from another session. Its source archive is intact: restore to a
  new directory instead of repairing it.

The sections below record the MVTec study and were last verified on 2026-08-31.

## MVTec boundary

The first authorized VOI fit is complete. PPO and the corrected Pareto sweep
remain blocked by the frozen research gate and have not been authorized as
reportable experiments.

## Current evidence

- `outputs/mvtec/` contains 25 validated manifest/checkpoint pairs: five
  categories by five split seeds, each with severity-specific calibration.
- Baseline A, oracle headroom, the corrected cascade, and the 1,875-row A–E
  comparison are complete.
- Real Tier 1/2/3 costs are calibrated on the RTX 4050.
- The powered restoration-divergence check is complete.
- Its 324 candidate-level outcomes contain 47 helpful and 78 harmful flips,
  which makes restoration-benefit gating a required comparison.
- Corrected diffusion and stochastic consistency experiments each contain
  2,940 observations with matching protocol hashes and clean provenance.
- Diffusion consistency is **not established**. The restorer changes
  predictions, so this is not explained by a no-op restoration path.
- The unified VOI ledger contains 59,616 rows. It combines inspection and
  restoration outcomes under resident and swapped hardware budgets.
- A frozen 108-source restoration-evaluation manifest declares the
  action-complete subset; every category is represented in every split.
- The paired cascade is tuned on VOI development sources and evaluated on the
  same 753 VOI test states used by the decision layer.
- The resumable two-step inspection oracle covers all 753 frozen test states
  and measures a mean sequential objective of 0.968825 without fitting.
- A source-grouped manifest assigns 737 images to development, calibration, or
  test. Candidate actions and split-seed copies of one source stay together.
- The abstention protocol contains 738 calibration observations and 741 test
  observations. The sets share no source images.
- The frozen 10% selective-risk target supports no threshold under the current
  Hoeffding bound. Keep human review enabled and make no autonomous-coverage
  claim unless a future frozen protocol passes this gate.
- The original additive VOI fit selected the same resolution action in every
  calibration state and produced a 14.08% harmful-action rate on the frozen
  test population. It was rejected.
- The corrective estimator uses nonlinear utility and harm heads trained only
  on development rows. Its harm cutoff is chosen only on calibration rows with
  a 95% one-sided bound. The resulting frozen-test harmful-action rate is
  6.37%, while retaining a 4.57 pp gain over STOP.
- The corrective model still does **not** pass the complete research gate: its
  objective trails the paired cascade by 2.61 pp and only 2/5 category-held-out
  folds meet the frozen 1 pp minimum gain. PPO therefore remains blocked.
- Because this corrective architecture was developed after the first frozen
  test failure, its test result is regression evidence, not a fresh
  confirmatory result. A publication claim needs a newly frozen external or
  genuinely untouched confirmation population.
- The additive v5 path engineers that next cycle without changing the v4
  record: category-agnostic regression and pairwise ranking, development-only
  source-group selection, and independent source calibration of a fixed harm
  predictor. A separate source partition selects thresholds with simultaneous
  risk bounds (model contract revision 3). It requires a verified external
  manifest is supplied; no v5 publication claim is currently authorized.
- The append-only evaluation registry enforces that distinction. The
  hash-verified inference adapter applies the fitted utility/harm policy to
  real candidate tables and always retains STOP. A separate restoration-claim
  diagnostic prevents zero restoration calls from counting as demonstrated
  restoration usefulness.
- `configs/voi_protocol.yaml` records deployment budgets and the go/no-go rules.
  `outputs/mvtec/voi_protocol_v4.json` immutably binds them, the paired
  baseline, the action-complete subset, and the sequential oracle to hashes.

The repository excludes local `data/` and `outputs/`. Historical synthetic
checkpoints under `checkpoints/` remain tracked only for provenance and must not
be quoted as MVTec results.

## Verify without training

```powershell
py -3.14 scripts/preflight.py --config configs/mvtec.yaml --artifacts-only
py -3.14 scripts/pretraining_readiness.py --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.evaluate_action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.unify_action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.paired_cascade --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.sequential_oracle --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.split_consistency --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.audit_voi_model --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.freeze_voi_protocol --config configs/mvtec.yaml
py -3.14 -m pytest -q
py -3.14 -m ruff check .
```

The readiness audit still describes the pre-fit artifact boundary. The fitted
model and gate live in `voi_model_audit.json` and `voi_go_no_go.json`. Their
current states are `RESEARCH_NO_GO` and deployment blocked; PPO is not
authorized.

The complete inference-only chain is resumable with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pretraining_protocol.ps1
```

It stops before PPO by default. To authorize training later, use the explicit
boundary:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pretraining_protocol.ps1 -StartTraining
```

That first fits the small VOI estimator and applies the frozen research gate.
Only a passing research gate runs the six-setting pill pilot, stops if
sustained learning is absent, evaluates the top two passing settings across
categories, freezes the PPO protocol, and launches seeded Pareto sweeps for
eligible categories. Deployment remains independently blocked until the
abstention gate is supported. Each stage resumes completed units after an
interruption.

The environment exposes remaining compute, target risk, hardware residency,
remaining steps, and review cost. MaskablePPO consumes action masks that reject
unaffordable actions, repeated view-resolution pairs, and redundant restoration
tiers. The MVP additionally masks restoration after the initial full-frame
state so online actions match the collected restoration evidence. Existing PPO
checkpoints remain audit-readable, but new runs use the expanded 15-scalar
observation contract.

The broader research direction remains preserved: post-crop restoration,
controller-selected review, budget-conditioned multi-profile policies, and
VOI-guided imitation initialisation are documented future extensions. They are
not claimed as completed MVP behavior.

## Environment

Use `py -3.14`; it is the configured CUDA interpreter. The measured system is
an NVIDIA GeForce RTX 4050 Laptop GPU with 6141 MiB and torch 2.10.0+cu128.

MVTec AD is not redistributed by this repository. Its original license and
attribution requirements still apply.
