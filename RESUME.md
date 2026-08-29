# Resume: training-ready boundary

State verified on 2026-08-29. The repository is complete through the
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
- The ActiveVision-VOI validation ledger contains 29,700 initial-state action
  rows across 2,970 category/seed/severity samples. Its label-aware oracle is a
  ceiling, not a deployable policy.
- The diffusion risk-coverage artifact is descriptive. It fits no threshold
  without a separate calibration input.

The repository excludes local `data/` and `outputs/`. Historical synthetic
checkpoints under `checkpoints/` remain tracked only for provenance and must not
be quoted as MVTec results.

## Verify without training

```powershell
py -3.14 scripts/preflight.py --config configs/mvtec.yaml --artifacts-only
py -3.14 scripts/pretraining_readiness.py --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.evaluate_action_ledger --config configs/mvtec.yaml
py -3.14 -m pytest -q
py -3.14 -m ruff check .
```

The readiness audit writes `outputs/mvtec/pretraining_readiness.json`. Its
successful terminal state is `READY_FOR_TRAINING`; it does not move model
weights.

The complete inference-only chain is resumable with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pretraining_protocol.ps1
```

It stops before PPO by default. To authorize training later, use the explicit
boundary:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pretraining_protocol.ps1 -StartTraining
```

That runs the six-setting pill pilot, stops if sustained learning is absent,
evaluates the top two passing settings across categories, freezes the protocol,
and launches seeded Pareto sweeps only for eligible categories. Each stage
resumes its completed units after interruption.

## Environment

Use `py -3.14`; it is the configured CUDA interpreter. The measured system is
an NVIDIA GeForce RTX 4050 Laptop GPU with 6141 MiB and torch 2.10.0+cu128.

MVTec AD is not redistributed by this repository. Its original license and
attribution requirements still apply.
