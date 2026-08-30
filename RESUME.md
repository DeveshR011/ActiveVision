# Resume: training-ready boundary

State verified on 2026-08-31. The repository is complete through the
non-training prerequisite. PPO and the corrected Pareto sweep have not been
authorized as reportable experiments.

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
- The VOI estimator code accepts a frozen set of pre-action features. Its audit
  fits no parameters and rejects label, correctness, post-action result, and
  utility as inputs.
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

The readiness audit writes `outputs/mvtec/pretraining_readiness.json`. It
reports research fitting and autonomous deployment separately. The current
states are `READY_FOR_FIRST_AUTHORIZED_FIT` and
`BLOCKED_NO_SUPPORTED_ABSTENTION_THRESHOLD`; neither state moves model weights.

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
