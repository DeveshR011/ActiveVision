# V5 workflow and remaining research gates

The separately authorized supervised VisA experiment is documented in
[VOI_VISA_WORKFLOW.md](VOI_VISA_WORKFLOW.md). It preserves the 120 confirmation
sources and does not replace or relabel the existing MVTec evidence.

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

### Official VisA acquisition and bootstrap

An external candidate is [VisA](https://github.com/amazon-science/spot-diff),
distributed by the authors under CC BY 4.0. Cite Zou et al.,
*SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and
Segmentation*, ECCV 2022. The importer pins the official split metadata to
commit `2a692ab575001cbde74d402d897a7286086c6199` and verifies its SHA-256.
The archive is about 1.93 GB. Keep it and all images under ignored `data/`;
do not commit them or private custodian records.

```powershell
New-Item -ItemType Directory -Force data/external/visa_20220922
curl.exe --fail --location --retry 3 --continue-at - --output data/external/visa_20220922/VisA_20220922.tar https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
curl.exe --fail --location --output data/external/visa_20220922/1cls.csv https://raw.githubusercontent.com/amazon-science/spot-diff/2a692ab575001cbde74d402d897a7286086c6199/split_csv/1cls.csv
py -3.14 -m activevision.experiments.import_visa_confirmation `
  --archive data/external/visa_20220922/VisA_20220922.tar `
  --split-csv data/external/visa_20220922/1cls.csv `
  --output data/external/visa_confirmation_v1
```

The default population has 120 sources: five normal and five anomalous official
test images per category, selected by fixed path hashes without model outcomes.
This deliberately balanced pilot is not an estimate of deployment prevalence.
The importer records archive/metadata hashes and extracts only selected regular
image files, never archive links. A failed import has no completed receipt; retry
with a new directory. Archive SHA-256 records acquired identity, not an
independently published checksum.

`acquisition.pending.json` is intentionally invalid for freezing. The custodian
must supply their identity, declaration time and truthful prior-use history in
a separate `acquisition.json`. Unknown history must not be replaced with false/0.
The import timestamp records local acquisition, not the original dataset creation.

```powershell
py -3.14 -m activevision.experiments.bootstrap_voi_v5 `
  --inventory data/external/visa_confirmation_v1/inventory.csv `
  --acquisition data/external/visa_confirmation_v1/acquisition.json `
  --output outputs/voi_v5_visa_run1
```

This prepares the population, freezes the protocol, and audits the ledger in
order. Add `--fit` explicitly to perform the small VOI fit after audit. Use a new
versioned output directory for each invocation. A failure records the failed
stage and never advances. The bootstrap never launches PPO or reads confirmation
outcomes. Fitting uses existing development/calibration ledger rows, not VisA.

VisA categories are not interchangeable with MVTec classifier categories. Before
confirmation evaluation, separately justify and seal the checkpoint mappings and
baseline plan described below; do not select them by trying confirmation labels.
An acquired population is not yet a valid external classifier comparison.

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

### Calibration feasibility gate (2026-09-15)

Readiness now fails before fitting if the fixed-grid source-level Hoeffding
bound cannot certify a non-STOP policy even at zero observed harm. A failed
audit writes `VOI_V5_BLOCKED_CALIBRATION_INFEASIBLE`, including the source count,
zero-error bound floor and required count, and exits nonzero. The 186-source
calibration population leaves 93 risk sources: its floor is 0.202414, above 0.10.
An always-STOP model remains loadable for historical analysis; it is not useful
evidence of action improvement.

`configs/voi_calibration_design_v1.json` freezes the data-expansion route, keeping
the predictor, threshold grid, split seed and 10% risk limit unchanged. It requires
764 independent calibration sources (382 for each half). Mathematically 763
total sources suffice for the zero-error bound because the odd source goes to
the risk half; the versioned plan deliberately specifies a balanced 764.
Positive observed harm requires more data: this is a necessary feasibility test,
not a guarantee of certification or useful actions.

The bootstrap binds this design by default. To freeze only a new design-bound
protocol against existing inputs (without claiming readiness):

```powershell
py -3.14 -m activevision.experiments.freeze_voi_protocol_v5 `
  --confirmation-manifest outputs/voi_v5_visa_run1/population/manifest.csv `
  --exposure-record outputs/voi_v5_visa_run1/population/exposure.json `
  --calibration-design configs/voi_calibration_design_v1.json `
  --output outputs/voi_v5_calibration_design_v1/protocol.json
```

Old protocols and fitted artifacts must not be overwritten. This freeze records
the new requirement; the current ledger still fails it. At the recorded 186
sources, the balanced plan needs 578 additional independent calibration images
with action outcomes. Do not count repeated seeds/severities as extra sources,
move exposed test data into calibration, or use the untouched VisA confirmation
population to repair calibration. Freeze a new ledger/protocol after obtaining
eligible calibration evidence, then audit before another fit.

Audit the available local supply before attempting expansion:

```powershell
py -3.14 -m activevision.experiments.audit_calibration_supply `
  --confirmation outputs/voi_v5_visa_run1/population/manifest.csv `
  --output outputs/calibration_supply_audit.json
```

This excludes every source in configured classifier train/validation/test
manifests, the complete old VOI ledger, and confirmation content hashes. It
deduplicates remaining images by content and binds all input manifests by hash.
Missing exclusion files block eligibility; candidate paths are only review
candidates, not certified independent calibration data. No labels are invented,
no old split is reassigned, and no action outcomes or training are generated.
If supply is insufficient, acquire independent images in the supported domains
or explicitly design a broader category/classifier experiment before collecting
outcomes. Unused categories and VisA images are not automatically interchangeable
with the existing five MVTec classifier domains.

### Authorized expanded-category calibration experiment

`expand_calibration` creates a separate experiment; it never overwrites the
five-category classifier manifests, checkpoints, VOI ledger or VisA confirmation.
It reserves 60 calibration sources in each of the ten remaining MVTec categories
(40 normal, 20 defective), excludes exact content overlap with all old classifier
splits, old ledger and confirmation, and then allocates classifier validation
and training from the remainder. Content hashes do not establish independence
between different photographs of the same physical object: this remains a
source-image-level study, not a claim of independent production batches.

```powershell
py -3.14 -m activevision.experiments.expand_calibration prepare `
  --confirmation outputs/voi_v5_visa_run1/population/manifest.csv `
  --output outputs/expanded_calibration_v1
py -3.14 -u -m activevision.experiments.expand_calibration run `
  --plan outputs/expanded_calibration_v1/plan.json --authorize-training
```

The default run uses one seed (0), existing classifier hyperparameters and
configured severities. Reserved calibration images are never passed to classifier
training, checkpoint selection or classifier probability calibration. No synthetic
positives are created. Training uses class weights and the real remaining defect
examples. All new categories contribute equally many calibration sources, with
the stated 2:1 normal/defect ratio; this is not a deployment-prevalence sample.

The runner checkpoints completed categories and outcome blocks with hashes;
resume uses the same command and rejects changed inputs. An interruption within
classifier training restarts that category, not completed categories. Missing
CUDA fails rather than silently starting a long CPU run. `status.json` records
running/completed/failed state. Only after all outcomes exist does it append them
as calibration rows, preserve old source splits, validate the combined ledger,
and report feasibility. Successful completion is expected to yield 786 total
calibration sources (186 original + 600 new), not 786 new sources.

New outcomes cover STOP, resolution and crops, not restoration. A larger source
count does not by itself establish safety under category shift, restoration
coverage, successful VOI calibration, or publication/deployment authorization.
Freeze a new v5 protocol against the resulting `unified_action_ledger.csv` and
run readiness before fitting VOI; the expansion command does not fit VOI or PPO.

The expansion runner also holds an OS-owned exclusive `run.lock` and updates
`heartbeat.json` every ten seconds, including PID, run ID and UTC timestamp.
The lock is released automatically if the process dies. Do not delete or replace
the lock file while a run may be active. A second runner is rejected.

```powershell
py -3.14 -m activevision.experiments.expand_calibration status `
  --plan outputs/expanded_calibration_v1/plan.json
```

Use `effective_status`, not a bare historical `RUNNING` field. Missing heartbeats
on old running records, or heartbeat ages greater than 90 seconds, report
`STALE_OR_INTERRUPTED` (not proof of process death). Normal failure/interruption
records a terminal heartbeat; a hard kill is detected through expiry. A recent
heartbeat establishes process activity, not training progress or completion.
Resume with the same `run --authorize-training` command; completed hashed
checkpoints/outcome blocks are reused and the incomplete category restarts.

After expansion completes, verify every checkpoint/block binding and reconstruct
the combined ledger before freezing and auditing a new protocol:

```powershell
py -3.14 -u -m activevision.experiments.finalize_expanded_calibration `
  --plan outputs/expanded_calibration_v1/plan.json `
  --exposure-record outputs/voi_v5_visa_run1/population/exposure.json `
  --output outputs/expanded_voi_v5_run1 --fit
```

Omit `--fit` for verification/freeze/audit only. Always use a new output directory.
The command verifies source files, original inputs, ten checkpoints, all severity
blocks, the reserved calibration populations and exact reconstruction of the
combined ledger. It never replaces the old fitted model. A failed stage blocks
all subsequent stages. Heartbeat/lock tracking also covers the VOI refit.
The final status records calibration action rate, gain and harm bound, but does
not treat those as external confirmation or automatically authorize PPO. With
393 risk sources the zero-error bound floor is about 9.85%; a small amount of
observed harm can still force STOP. Do not relax the frozen 10% target to pass.

### Threshold diagnostics and a corrective utility-margin experiment

```powershell
py -3.14 -m activevision.experiments.diagnose_voi_thresholds `
  --run outputs/expanded_voi_v5_run1 `
  --ledger outputs/expanded_calibration_v1/unified_action_ledger.csv `
  --output outputs/expanded_voi_v5_run1/threshold_diagnostics_v1.json
py -3.14 -m activevision.experiments.voi_utility_margin `
  --run outputs/expanded_voi_v5_run1 `
  --ledger outputs/expanded_calibration_v1/unified_action_ledger.csv `
  --output outputs/voi_utility_margin_v1
```

The diagnostic replays exactly the saved risk-calibration source IDs and fixed
102-threshold grid, not test or confirmation. It separates nonpositive predicted
utility, affordability, harm-score rejection, observed source-mean harm and
confidence-bound rejection. Identical admitted candidate sets reuse the shared
selector's decisions; statistical bounds are still computed for every threshold.

The margin experiment changes one decision rule: an action must exceed a
development-selected predicted advantage over STOP. Six margins are compared
using source-grouped out-of-fold development predictions. These are selection
scores, not an independent evaluation of the selected margin. The selected margin
and input hashes are frozen before replaying the saved calibration partition.
Harm calibration, the 102-threshold confidence allowance and 10% risk target are
unchanged. An unsuccessful correction must remain unsuccessful; do not manually
pick another margin after looking at calibration results.

This is explicitly a corrective offline experiment because earlier calibration
results motivated it. It does not create a new confirmatory result, overwrite
the original model, expose VisA, or produce a deployable model bundle. Even if
it yields useful calibrated actions, independent confirmation and the remaining
research gates are still required. A result that still selects STOP is recorded
as such rather than promoted to a positive result.

The first recorded correction selected margin 0.05 and still returned STOP.
At harm threshold 1.0, observed source-mean harm fell from 0.08666 to 0.05923,
but the upper bound remained 0.15770. Full aggregate reports are tracked as
`artifacts/voi_threshold_diagnostics_v1.json` and
`artifacts/voi_utility_margin_diagnostics_v1.json`, with the frozen experimental
specification in `artifacts/voi_utility_margin_protocol_v1.json`. These are
JSON-normalized publication copies; recorded SHA-256 values refer to the original
local run artifacts, not reformatted copies. No source images or source IDs are
included. `voi_margin_corrective_result_v1.json` records the negative verdict.

#### V2: select against the available certification budget

The v1 development selector allowed the full 10% empirical risk, ignoring the
confidence allowance that calibration subsequently adds. V2 subtracts that
allowance using only the number of risk sources, delta and threshold count:
`development_harm_budget = 0.10 - sqrt(log(102 / 0.05) / (2 * risk_sources))`.
At 393 sources the development selection budget is 0.001534. This is a selection
heuristic aligned with the later gate, not a guarantee of transfer or safety.
Calibration outcomes are not used to choose the margin. V1 remains available.

```powershell
py -3.14 -m activevision.experiments.voi_utility_margin `
  --run outputs/expanded_voi_v5_run1 `
  --ledger outputs/expanded_calibration_v1/unified_action_ledger.csv `
  --design configs/voi_utility_margin_v2.json --output outputs/voi_utility_margin_v2
```

V2 selected margin 0.5 on grouped development data. At calibration harm threshold
1.0 it admits three candidate rows, has zero observed harm, and passes the
unchanged numerical risk bound (0.098466). However, source-mean net utility is
-0.00008482: those rare actions do not earn back their cost. STOP still wins.
This resolves the selection-budget mismatch, not the lack of useful policy
behavior. No policy is promoted to deployment, PPO or confirmatory claims.
The tracked v2 protocol and diagnostics are normalized copies of the original
local artifacts, as with v1. Repeated calibration-driven development is explicitly
corrective; a passed bound here would not establish untouched-set confirmation.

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

### Pre-confirmation usefulness screen

Sealing, generation and evaluation now fail closed unless the hash-verified
model's own calibration evidence agrees with its audit and demonstrates all of:
an active calibrated threshold, a positive non-STOP action rate, strictly
positive net utility over STOP, and a harm upper bound at or below 10%.
Generation/evaluation repeat this check before recording exposure or reading
labels/outcomes, including when using older seals. Missing, non-finite or
mismatched evidence is rejected. Standalone image demonstrations remain usable
with a STOP-only model; this screen does not change its decisions.

This is a necessary progression screen, not a new statistical guarantee,
publication result or PPO/deployment authorization. The expanded fitted v5 model
still fails because it is STOP-only. The offline v2 margin experiment does not
replace that model: its few safe actions had negative net utility. Useful
non-STOP behavior remains an unresolved research result, not a threshold to
force. Further model changes require a new versioned development-only experiment;
do not choose another margin from the inspected calibration results or use VisA
confirmation to tune it.

### Exact-cost utility experiment (development only)

`activevision.experiments.voi_cost_aware` tests a pre-cost value regressor, then
subtracts the frozen protocol's measured cost exactly. Direct price features are
neutralized in the learned head; STOP scores exactly zero. This is an alternative
modeling assumption, not evidence that the existing net-utility regression was
incorrect. The existing v5 model, loader and calibration are unchanged.

```powershell
py -3.14 -m activevision.experiments.voi_cost_aware `
  --run outputs/expanded_voi_v5_run1 `
  --ledger outputs/expanded_calibration_v1/unified_action_ledger.csv `
  --output outputs/voi_cost_aware_new_run
```

The runner freezes hashes and settings before fitting, uses source-grouped
development folds, reserves the certification uncertainty allowance, and compares
against the original regressor on the identical folds and margin grid. It never
replays calibration outcomes or evaluates test/confirmation. Existing output
directories are refused. It does not export a deployment model.

The completed paired run on 367 development sources returned **DEVELOPMENT_NO_GO**:
both methods selected margin 0.5, but the exact-cost model's selected utility gain
was 0.00064335 versus 0.00127914 for the original regressor. Its source-mean
empirical harm was 0.00090827 versus zero for the original. These are selection
scores, not independent performance estimates or safety certification. Positive
but inferior development utility does not justify replacing the existing model.
The hypothesis did not resolve useful non-STOP behavior; STOP remains deployed.

Tracked reports are `artifacts/voi_cost_aware_v1_result.json` and
`artifacts/voi_cost_aware_v1_protocol.json`. They are normalized copies; hashes
refer to the original local run artifacts and implementation at execution time.
No new calibration, confirmation, PPO or deployment authorization was obtained.

### Corrective KL margin experiment and working demo

The new `configs/voi_kl_margin_v1.json` experiment keeps the 10% target, 5%
confidence allowance, source-image risk unit and 102-threshold search. It inverts
the bounded-variable Chernoff-KL inequality rather than its looser quadratic
Hoeffding relaxation. The bound is valid for independent source means in [0, 1],
not just binary observations; seed/severity copies are averaged within source.
See [Kakade, Stat 928 lecture 6, theorem 2.1](https://homes.cs.washington.edu/~sham/courses/stat928/lectures/lecture06.pdf).
The union bound still pays for all 102 thresholds, including duplicates.

Development-only selection chose margin 0.3 before replaying calibration. On
393 risk sources, the selected policy produced source-averaged action rate
4.4105%, net gain 0.00051067, empirical harm 0.8199%, and KL upper bound 4.0077%.
The corresponding old Hoeffding bound was 10.6665%. This is **corrective evidence**:
changing the method after prior calibration exposure cannot establish a fresh
95% certification claim. External shift is not covered either. Older frozen
protocols, models, and their failed results remain unchanged.

The adapter reproduced all 1,269 recorded decisions: 1,208 STOP, 26 crops and
35 resolution changes. A real image/checkpoint demo also executed a resolution
change with two classifier calls. No labels or post-action outcomes enter the
adapter. It validates experiment/model/protocol/artifact hashes, preserves the
original estimator, and always marks decisions corrective and unauthorized.

Important limits: 11 of the 61 active decisions were harmful (18.03% descriptive
active-state harm), despite low average policy risk including STOP. The positive
gain remains far below the full research gate's 0.01 minimum. This is not a
successful research comparison, fresh certification, or permission to deploy.

```powershell
py -3.14 -m activevision.experiments.voi_kl_margin `
  --run outputs/expanded_voi_v5_run1 `
  --ledger outputs/expanded_calibration_v1/unified_action_ledger.csv `
  --output outputs/voi_kl_margin_new_run

py -3.14 -m activevision.experiments.replay_corrective_kl `
  --run outputs/expanded_voi_v5_run1 --experiment outputs/voi_kl_margin_new_run `
  --ledger outputs/expanded_calibration_v1/unified_action_ledger.csv `
  --output outputs/voi_kl_margin_new_run/replay.json
```

For an image demonstration, add `--corrective-kl-experiment <experiment-folder>`
to the existing `inspect_image_v5` command. Without this explicit opt-in, normal
v5 behavior is unchanged. Confirmation remains blocked; the corrective adapter
does not replace the normal fitted-model loader or its progression guard.

Tracked evidence: `artifacts/voi_kl_margin_v1_summary.json`. Full threshold
diagnostics and decisions remain in the local versioned experiment directory.

Remaining research work: achieve meaningful gains with lower active-action harm
using development data; lock a revised method before obtaining fresh independent
calibration evidence; justify and seal external classifier mappings and paired
baselines; then evaluate untouched confirmation, category-transfer and restoration
gates. Only passing research gates can justify the PPO pilot and subsequent
seeded comparisons. Deployment additionally requires supported abstention-risk
calibration. The working corrective demo does not remove these requirements.

### Joint utility and active-harm development screen

`voi_active_harm` fits both utility and harm heads within each source-grouped
development fold. It compares the fixed 24 combinations in
`configs/voi_active_harm_v1.json`, requiring gain >= 0.01, average policy harm
<= 0.10, and active source-weighted harm <= 0.10. The last quantity is the ratio
of average within-source harm to average within-source action rate. The separate
raw active-state harm rate is also reported. These are selection estimates, not
confidence bounds, guarantees, or category-held-out results.

```powershell
py -3.14 -m activevision.experiments.voi_active_harm `
  --run outputs/expanded_voi_v5_run1 `
  --ledger outputs/expanded_calibration_v1/unified_action_ledger.csv `
  --output outputs/voi_active_harm_new_run
```

The completed v1 search returned **DEVELOPMENT_NO_GO**. Its highest-gain setting
scored 0.045382 but had 14.895% active source-weighted harm (15.504% raw active-state
harm). The best setting meeting the active harm limit gained only 0.001279,
below the 0.01 requirement. No candidate was promoted, no new calibration outcomes
were used, and no confirmation was evaluated. Full scores and frozen experiment
metadata are tracked in `artifacts/voi_active_harm_v1_{result,protocol}.json`.

New confirmation seals additionally require `checkpoint_mapping_rationale`, a
nonblank explanation for every external category, `baseline_rationale`, and
`uses_confirmation_outcomes_for_selection: false` in the plan. These are explicit
declarations, not independent proof that a cross-dataset classifier is suitable.
Existing historical seals retain their original meaning.

Fresh calibration and confirmation remain blocked on experimental inputs and a
successful method, not missing permission flags. The VisA acquisition declaration
does not supply category-compatible classifiers, validate an arbitrary mapping
to MVTec classifiers, or make exposed calibration outcomes fresh. Do not overwrite
the original protocol, recycle calibration as independent evidence, or generate
confirmation outcomes before those decisions are justified and sealed.
