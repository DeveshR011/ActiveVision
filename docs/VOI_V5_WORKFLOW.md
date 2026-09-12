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

`scripts/voi_decide.py` accepts the v5 model, summary and frozen protocol through
its existing options. Inputs contain one state's pre-action features, action
identities, budget flags and state identifiers. Target columns are rejected.
Inference and offline evaluation use the same STOP/affordability/harm selector.

This confirmation workflow currently measures initial inspection actions. It
does not generate restoration outcomes or establish sequential-policy headroom.
Reports explicitly retain `ppo_authorized`, `deployment_authorized`, and
`publication_claim_authorized` as false. Restoration contribution and the full
research/deployment gates still need evidence before those authorizations change.
