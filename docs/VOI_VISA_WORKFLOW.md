# Separate supervised VisA experiment

This experiment was authorized separately from the MVTec study. It trains one
ResNet18 classifier per VisA category, seed 0, for 30 epochs. It uses real binary
labels, not synthetic anomalies. It is **not** the official unsupervised VisA
benchmark. Once VisA is used for development, the reserved 120 images represent
held-out VisA confirmation, not unseen-dataset generalization.

## Frozen population

The official metadata and archive are checked against the existing acquisition
receipt. Every training/validation/development/calibration source is checked by
content hash against the 120 reserved confirmation sources. No confirmation
labels or model outcomes are loaded by this workflow. Content deduplication does
not establish independence between photographs of the same physical object, or
prove absence of exposure outside this recorded workflow.

The v1 reservation has 7,267 classifier-training images, 1,814 classifier-validation
images, 540 VOI-development images, and 1,080 calibration images. Every category
reserves 30 normal plus 15 anomalous development images and 60 normal plus 30
anomalous calibration images. Classifier validation is separate from both.
The plan includes absolute source paths and hashes; data and weights stay local.
The runner uses the plan's explicit paths rather than discovering samples through
the general config's `dataset_root` field.

## Commands and stage boundaries

```powershell
py -3.14 -m activevision.experiments.visa_experiment prepare
py -3.14 -m activevision.experiments.visa_experiment verify
py -3.14 -m activevision.experiments.visa_experiment run --authorize-training
py -3.14 -m activevision.experiments.visa_experiment status
```

Default artifacts live in `outputs/visa_experiment_v1`. Preparation refuses an
existing output directory. Verification rechecks all source and configuration
hashes. Training resumes only completed, hash-bound checkpoints/outcome blocks;
an interrupted classifier without a completed checkpoint restarts that category.
Heartbeat and OS locking prevent duplicate runs and expose stale processes.

The initial run produces **development outcomes only** at severities 0, 2 and 4,
using resident and swapped cost profiles. It never reads calibration images for
inference, mixes old MVTec outcomes into the new ledger, evaluates confirmation,
fits a VOI estimator, or launches PPO. A completed stage reports
`VISA_DEVELOPMENT_READY`; this is not training or deployment authorization for a
VOI controller.

Use the isolated joint-policy lifecycle after development outcomes finish.
The first command screens margin/harm-cutoff pairs using source-grouped
development folds, then fits and freezes only a passing candidate. It does not
read calibration outcomes. A failed screen exports diagnostics but **no model**.
Use a new versioned output directory; existing freezes are never overwritten.

```powershell
py -3.14 -m activevision.experiments.voi_joint_lifecycle fit-freeze `
  --plan outputs/visa_experiment_v1/plan.json `
  --output outputs/visa_joint_v1 --authorize-training

# Only after DEVELOPMENT_POLICY_FROZEN:
py -3.14 -m activevision.experiments.voi_joint_lifecycle collect `
  --frozen outputs/visa_joint_v1 `
  --authorize-calibration

py -3.14 -m activevision.experiments.voi_joint_lifecycle calibrate `
  --frozen outputs/visa_joint_v1 --output outputs/visa_joint_certified_v1

# Only a CALIBRATION_PASS bundle permits this offline decision command:
py -3.14 -m activevision.experiments.voi_joint_lifecycle decide `
  --bundle outputs/visa_joint_certified_v1 --candidates candidates.csv
```

This requires all 12 existing, verified classifier checkpoints. It checks the
policy's recorded training groups and uncalibrated state, then writes a persistent
`calibration_lock.json` binding the plan, policy and classifier hashes **before**
any calibration outcomes are computed. Resume with the identical policy is
allowed; substitution is rejected. The policy file must be a trusted local
artifact because joblib deserialization can execute code. Recorded training
groups are provenance metadata, not independent proof of training history.

The additional `joint_lifecycle_lock.json` binds the selected margin/cutoff,
implementation, and certification rule before collection. A legacy collection
cannot be retrospectively declared fresh under this lifecycle. Resume is allowed
only with the identical binding. Do not rerun the completed classifier stage
after changing its implementation: its original runner contract remains frozen.

Selection, calibration, and inference use the same rule: positive utility after
the fixed margin, predicted mean harm below the fixed cutoff, affordable actions,
and exact-zero STOP fallback. Mean harm is a filtering score, **not** a conformal
per-action guarantee. Certification does not refit predictors or search thresholds;
the exported model is byte-identical to the development freeze.

Certification averages repeated states within each source and uses simultaneous
Hoeffding bounds for source-average harm and action rate (total delta 0.05).
The active-harm upper bound is the harm upper bound divided by the action-rate
lower bound. Both risk bounds must be at most 10%, with observed paired gain at
least 0.01. This assumes independent source images from the target population;
deduplication cannot prove that assumption. Utility gain is descriptive, not a
confidence-certified performance improvement. Sparse action use can still fail.

The release includes frozen predictors, rule, selection evidence, calibration
verdict, selected outcomes and integrity hashes. Load only trusted local bundles:
hashes detect accidental changes, not malicious replacement of the entire bundle.
`LoadedJointPolicy.decide` rejects target-only inputs and failed calibration.
It is an offline adapter, not autonomous-deployment authorization.

Fresh calibration passing alone does not authorize confirmation, PPO or deployment.
A separately sealed confirmation comparison and research verdict remain necessary.
Do not merge these outcomes into the exposed MVTec calibration experiment or
change a method after seeing the reserved outcomes while still calling them fresh.

## Canonical VisA routing and release

The main runner supports `-Dataset visa -VisaStage audit` with explicit
`-VisaPlan`; it never uses MVTec defaults on this route. Other stages are
`fit-freeze` (requires `-StartTraining`, plan and new `-VisaOutput`), `collect`
(requires `-VisaFrozen` and `-AuthorizeCalibration`), `calibrate` (frozen policy
and new output), and `prepare-confirmation` (plan, `-VisaBaselines`, output).

Baseline JSON explicitly supplies `fixed_action_keys`, `cascade_action_keys`
(starting with `stop`), `cascade_confidence`, `severities`, `baseline_rationale`,
and `uses_confirmation_outcomes_for_selection: false`. Actions and severities
must exist in development. Preparation seals same-category classifier mappings,
verified checkpoint hashes, baseline settings and config/protocol/population
hashes. Identical repeats are allowed; changes require a new versioned filename.
This is preparation only, not a legacy v5 evaluation seal. No confirmation labels
or predictions are consumed. A joint-policy confirmation evaluation adapter and
passing gates remain required; the VisA route rejects `-EvaluateConfirmation`.
The scope remains held-out VisA, not unseen-dataset transfer.

`configs/visa_confirmation_baselines_v1.json` is an explicit **untuned** reference
chosen after calibration v1 failed and before any confirmation evaluation. It
does not satisfy a research gate requiring a development-tuned cascade. Use it
with `-VisaBaselines` to reproduce `outputs/visa_confirmation_preparation_v1.json`.

```powershell
py -3.14 -m activevision.experiments.visa_workflow export `
  --bundle outputs/visa_joint_certified_v1 --archive outputs/visa_joint_release_v1.zip
py -3.14 -m activevision.experiments.visa_workflow restore `
  --archive outputs/visa_joint_release_v1.zip --output outputs/visa_joint_restored_v1
py -3.14 -m activevision.experiments.visa_workflow verify `
  --bundle outputs/visa_joint_restored_v1
```

The archive contains predictors, contract, selection evidence, verdict, selected
outcomes and integrity manifests. Images and classifier weights are excluded:
it supports candidate-table inference, not image execution or collecting data on
a new machine. Recorded plan paths remain provenance only for restored inference.
Use the matching source implementation and scikit-learn version in the contract.
Restore rejects overwrites, unexpected/duplicate/traversal members and hash
mismatches before model loading. Only restore trusted archives: joblib can execute
code, and hashes are not signatures. Review local provenance before sharing.
Failed-gate bundles remain inspectable but cannot decide.

The v1 calibration population is now exposed. A new model cannot call those
outcomes fresh; collection locks reject policy substitution.

## Joint policy v2: certification-aware development selection

The v1 joint policy failed fresh calibration only on its active-harm bound
(0.145 against 0.10). Development-only diagnostics show that the v1
ratio-of-Hoeffding-bounds certificate cannot pass at any realistic source
count, and that v1 selection ignored certification slack. The
[v2 design](superpowers/specs/2026-10-26-visa-joint-v2-design.md) changes
three things and keeps every target:

- **Certificate.** One empirical-Bernstein bound on the source-level excess
  active harm `h - 0.1·a` (δ 0.025), plus policy harm ≤ 0.10 (δ 0.025) and
  gain ≥ 0.01.
- **Rule.** A penalised score `utility − λ·harm − margin` with an optional
  resolution-only action set. λ = 0 with all actions reproduces v1.
- **Selection.** Each cell must pass the certificate in ≥ 80% of source
  bootstraps at the pre-declared `N_plan = 1500`. A nested source-fold
  guard must keep the mean held-out pass probability at ≥ 0.60.

```powershell
py -3.14 -m activevision.experiments.voi_joint_v2 fit-freeze `
  --plan outputs/visa_experiment_v1/plan.json `
  --output outputs/visa_joint_v2_1 --authorize-training
```

This step reads only the development ledger and refuses an existing output
directory. It has no collect or calibrate stage. A `DEVELOPMENT_NO_GO` exports
no model. A `DEVELOPMENT_POLICY_FROZEN` bundle is still not certified. The v1
calibration and confirmation sources remain unusable for certifying it.

## Re-split experiment

To leave a fresh population, `visa_resplit` reserves 1,512 sources at the development
2:1 ratio and moves the exposed v1 calibration images into classifier training only.
It keeps the same 540 development images and retrains every classifier.

```powershell
py -3.14 -m activevision.experiments.visa_resplit prepare
py -3.14 -m activevision.experiments.visa_resplit verify
py -3.14 -m activevision.experiments.visa_resplit run --authorize-training
py -3.14 -m activevision.experiments.voi_joint_v2 fit-freeze `
  --plan outputs/visa_experiment_v2/plan.json `
  --output outputs/visa_joint_v2_resplit --authorize-training
```

The selection ended `DEVELOPMENT_NO_GO`: 0 of 54 cells were eligible and the guard
scored 0.0. No model was exported, and no outcome was collected for the fresh images.

## Ensemble experiment (v3)

Pre-registered in [the v3 design](superpowers/specs/2026-11-06-visa-joint-v3-ensemble-design.md)
after the re-split `DEVELOPMENT_NO_GO`. Each category gets three classifier seeds; the
re-split seed 0 is reused, and the plan shares the re-split's fresh population.

```powershell
py -3.14 -m activevision.experiments.visa_ensemble prepare
py -3.14 -m activevision.experiments.visa_ensemble run --authorize-training
py -3.14 -m activevision.experiments.voi_joint_v2 fit-freeze `
  --plan outputs/visa_experiment_v3/plan.json `
  --output outputs/visa_joint_v3 --authorize-training
```

The selection ended `DEVELOPMENT_POLICY_FROZEN` on 2026-11-06. With the owner's
approval, the one fresh collection and certification followed the same day:
**`CALIBRATION_PASS`** in `outputs/visa_joint_v3_certified` (numbers in the v3 design).
This certifies the policy on fresh VisA sources. It is not confirmation, PPO or
deployment authorization.

## What remains

Done: classifiers, development outcomes, the v1 freeze and its one calibration
(`CALIBRATION_NO_GO`), preparation-only confirmation sealing, the v2 development
freeze (`outputs/visa_joint_v2_1`), and the re-split with its `DEVELOPMENT_NO_GO`
(`outputs/visa_joint_v2_resplit`). The earlier `outputs/visa_joint_v2` predates later
edits to `voi_joint_v2.py` and no longer loads.

The project owner accepted the re-split `DEVELOPMENT_NO_GO` on 2026-11-05 and then
chose the pre-registered v3 ensemble, which froze `outputs/visa_joint_v3`.

The v2 collect and calibrate stages exist in `voi_joint_v2_certify`, kept apart so
frozen v2 bundles keep loading. They accept only a `DEVELOPMENT_POLICY_FROZEN` bundle
on a re-split plan. Collection refuses a population that another lifecycle already
exposed, or one smaller than `N_plan`. Its lock binds the policy before any outcome
exists, and certification applies certificate A once, without refitting:

```powershell
py -3.14 -m activevision.experiments.voi_joint_v2_certify collect `
  --frozen <frozen v2 bundle> --authorize-calibration
py -3.14 -m activevision.experiments.voi_joint_v2_certify calibrate `
  --frozen <frozen v2 bundle> --output <new certified directory>
```

`outputs/visa_joint_v3` is the only bundle that qualifies: `outputs/visa_joint_v2_resplit`
exported no model, and `outputs/visa_joint_v2_1` was frozen on the exposed v1 plan.
Finished on 2026-11-06:

1. ~~One collection and certification on the fresh images.~~ Done: `CALIBRATION_PASS`.
2. ~~Development-tuned baselines.~~ Done: `configs/visa_confirmation_baselines_v3.json`.
3. The v3 policy's confirmation was not run, because it trailed the cascade on the
   fresh images.
4. The v4 per-category × severity threshold rule
   ([design](superpowers/specs/2026-11-06-visa-v4-threshold-policy-design.md)) used the
   120 confirmation sources once:

```powershell
py -3.14 -m activevision.experiments.visa_v4_threshold fit
py -3.14 -m activevision.experiments.visa_v4_threshold seal
py -3.14 -m activevision.experiments.visa_v4_threshold confirm --authorize-confirmation
```

   Result: `NO_GO`. It beat the cascade by +0.026, but harm was 10.56% against 10%.
   No untouched VisA population remains. PPO and deployment stay blocked.

The design creates an independent experimental opportunity; it does not promise
that the 0.01 utility and 10% harm requirements will pass.
