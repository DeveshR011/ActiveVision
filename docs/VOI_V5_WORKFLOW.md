# V5 workflow and remaining research gates

Use the canonical runner with `-VOIVersion 5`; omitting the option retains v4.
The v5 route audits by default. `-StartTraining` fits VOI after a successful audit.
It does not authorize PPO. Readiness writes a separate file so an audit cannot
replace the fitted model summary.

Model contract revision 3 adds final selection on full development groups,
strict ledger auditing, and schema-routed live inference. Outer folds estimate
the selection procedure and are never used to pick the final configuration.
The candidate model, feature schema, and safety rules must match the frozen
contract. Changed contracts require a new frozen filename.

## Acquisition and exposure

If the supplied images are listed in an inventory CSV containing
`confirmation_id,dataset_id,category,sample_path,label`, prepare the manifests with:

```powershell
py -3.14 -m activevision.experiments.prepare_confirmation_v5 `
  --inventory external/inventory.csv --acquisition external/acquisition.json `
  --output external/prepared_v1
```

The acquisition JSON uses the fields below except `manifest_sha256`, which the
command computes. Image paths resolve relative to the inventory. Preparation
verifies images and writes labels separately; it does not claim the population
is frozen. The freezer must still check overlap with the development sources.

Supply the external CSV described in `configs/voi_confirmation_manifest.schema.json`.
Also supply an exposure JSON with these fields:

```json
{
  "manifest_sha256": "SHA256_OF_THE_EXTERNAL_CSV",
  "custodian": "Person responsible for the acquisition record",
  "acquisition_uri": "Dataset source or acquisition record URI",
  "acquired_at": "2026-09-01T00:00:00+00:00",
  "declared_at": "2026-09-02T00:00:00+00:00",
  "used_for_development": false,
  "prior_model_evaluations": 0
}
```

These values must describe the actual history. The declaration is recorded as
a custodian attestation, not independent proof that nobody inspected the data.
Files are hashed and compared with known development sources before freezing.

```powershell
py -3.14 -m activevision.experiments.freeze_voi_protocol_v5 `
  --confirmation-manifest external/manifest.csv --exposure-record external/exposure.json `
  --output outputs/mvtec/voi_protocol_v5_r3.json
powershell -File scripts/run_pretraining_protocol.ps1 -VOIVersion 5 `
  -FrozenVOIProtocol outputs/mvtec/voi_protocol_v5_r3.json
```

Only add `-StartTraining` when intending to fit the VOI estimator.

## Seal before generating outcomes

Provide binary external labels in a separate CSV with columns
`confirmation_id,label`. Provide a plan JSON with explicit mappings from each
external category to existing classifier checkpoints and frozen baseline rules:

```json
{
  "checkpoints": {"external_category": {"0": "checkpoints/classifier.pt"}},
  "severities": [0, 4],
  "fixed_action_keys": ["resolution:128"],
  "cascade_action_keys": ["stop", "resolution:96", "resolution:128"],
  "cascade_confidence": 0.9
}
```

Choose baseline actions and thresholds using development evidence before sealing.
The example threshold is illustrative, not a tuned experimental result. Every
checkpoint must have calibration for each requested severity. Action keys must
exist in the configured inspection action space. Use repository-relative or
absolute checkpoint paths. The external image paths are relative to their CSV.

```powershell
py -3.14 -m activevision.experiments.confirmation_v5 seal `
  --seal outputs/mvtec/confirmation_seal_v1.json `
  --manifest external/manifest.csv --exposure-record external/exposure.json `
  --labels external/labels.csv --plan external/plan.json `
  --config configs/mvtec.yaml --protocol configs/voi_protocol_v5.yaml `
  --frozen-protocol outputs/mvtec/voi_protocol_v5_r3.json `
  --model outputs/mvtec/voi_model_v5.joblib --summary outputs/mvtec/voi_model_v5_audit.json
powershell -File scripts/run_pretraining_protocol.ps1 -VOIVersion 5 `
  -FrozenVOIProtocol outputs/mvtec/voi_protocol_v5_r3.json `
  -EvaluateConfirmation -ConfirmationSeal outputs/mvtec/confirmation_seal_v1.json
```

Generation runs the existing classifier over STOP, crops and resolution actions,
writing resumable per-source/seed/severity blocks. Every block binds the seal and
CSV hash. Evaluation verifies the exact source/seed/severity/hardware population,
then scores VOI, STOP, fixed baselines and the sealed cascade on paired states.
Cascade costs accumulate across stages and must stay within the budget. Scores
are averaged per source image.

Exposure reservations are written before outcomes are read. Keep the canonical
`artifacts/voi_confirmation_attempts_v5` directory across runs and protocol
versions. Overlapping populations with prior evaluations are marked corrective.
An interrupted evaluation still consumes an exposure attempt; changing models or
protocol names cannot restore an untouched designation. Moving to an empty
registry loses that history, so preserve it with the experiment artifacts.

## Live inference and limits

Run one complete image demonstration with existing fitted artifacts:

```powershell
py -3.14 -m activevision.experiments.inspect_image_v5 `
  --image external/example.png --checkpoint checkpoints/classifier.pt `
  --model outputs/mvtec/voi_model_v5.joblib --summary outputs/mvtec/voi_model_v5_audit.json `
  --frozen-protocol outputs/mvtec/voi_protocol_v5_r3.json `
  --category external_category --severity 0 --output outputs/demo_v1
```

The output must be a new directory. It contains `decision.json` and
`selected_view.png`. The runner observes the image once, builds pre-action
features, and classifies only the selected crop/resolution if the policy does
not STOP. It records initial and incremental compute costs separately, matching
the training ledger's budget after initial observation. Severity describes the
input and selects checkpoint calibration; this command does not degrade images.
It is a demonstration runner, not an autonomous-deployment authorization.

Each confirmation comparison now includes an inspection verdict. To independently
verify a saved result's seal, outcome hash and registry reservation:

```powershell
py -3.14 -m activevision.experiments.evaluate_results_v5 `
  --seal outputs/mvtec/confirmation_seal_v1.json `
  --result artifacts/voi_confirmation_attempts_v5/result-000002.json `
  --output outputs/mvtec/inspection_verdict_v1.json
```

Use the result filename printed by your evaluation; attempt numbers can differ.
Inspection PASS requires the frozen gain-over-STOP, gain-over-cascade, measured
source-level harm, and population-size checks. This measured comparison is
distinct from deployment risk certification. A corrective evaluation retains its
exposure status even when its inspection metrics pass.

`scripts/voi_decide.py` accepts the v5 model, summary and frozen protocol through
its existing options. Inputs contain one state's pre-action features, action
identities, budget flags and state identifiers. Target columns are rejected.
Inference and offline evaluation use the same STOP/affordability/harm selector.

This confirmation workflow currently measures initial inspection actions. It
does not generate restoration outcomes or establish sequential-policy headroom.
The verdict reports named missing checks for restoration, sequential headroom,
category-held-out experiments and deployment risk. Research/deployment flags
remain blocked by those missing checks even if inspection passes. The inspection
outcomes cannot supply that evidence or authorize a publication-level claim.
