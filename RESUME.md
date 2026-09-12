# Resume: post-VOI safety-gate boundary

State verified on 2026-08-31. The first authorized VOI fit is complete. PPO
and the corrected Pareto sweep remain blocked by the frozen research gate and
have not been authorized as reportable experiments.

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
