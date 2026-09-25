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

After selecting a method on development data, freeze an uncalibrated
`RankedVOIEstimator` fitted on exactly those development sources. The later
collection command is deliberately separate:

```powershell
py -3.14 -m activevision.experiments.visa_experiment collect-calibration `
  --frozen-model <development-selected-uncalibrated-model.joblib> `
  --authorize-calibration
```

This requires all 12 existing, verified classifier checkpoints. It checks the
policy's recorded training groups and uncalibrated state, then writes a persistent
`calibration_lock.json` binding the plan, policy and classifier hashes **before**
any calibration outcomes are computed. Resume with the identical policy is
allowed; substitution is rejected. The policy file must be a trusted local
artifact because joblib deserialization can execute code. Recorded training
groups are provenance metadata, not independent proof of training history.

Fresh outcomes alone do not constitute calibration certification. A new VOI
protocol, fitting/calibration audit and research verdict remain necessary.
Do not merge these outcomes into the exposed MVTec calibration experiment or
change a method after seeing the reserved outcomes while still calling them fresh.

## What remains after classifiers finish

1. Select and freeze a useful VOI method on the new development ledger.
2. Collect and calibrate against the policy-bound fresh outcomes once.
3. Seal same-category VisA checkpoint mappings and predeclared fixed/cascade
   baselines under a new protocol, with explicit selection rationales.
4. Only after the appropriate gates pass, evaluate the untouched confirmation
   images. PPO and deployment remain separately gated.

The design creates an independent experimental opportunity; it does not promise
that the 0.01 utility and 10% harm requirements will pass.
