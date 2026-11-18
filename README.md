# ActiveVision

Cost-aware visual inspection. A policy decides, for each part image, whether to
restore it, whether to look again at higher resolution, and whether to decide
automatically or hand the part to a person. Every policy must pass a frozen gate on
images it has never seen before it may be used.

The project began as a reinforcement-learning design: an agent choosing where to look
and when to call classical, GAN or diffusion restoration. That agent was never
trained, because the cheaper policies had to pass the gate first. Most of this
repository is the record of those experiments. The policy that did pass is a small
table policy with cheap restoration, and it is the part you can run.

> **Status, 2026-11-11.** One inspection policy has passed every check of the frozen
> gate and is deployable: **3CAD g5** passed all eleven checks on a sealed hold-out of
> 1,050 parts that no design had read (`CAD3_G5_RESEARCH_AND_DEPLOYMENT_GO`). The claim
> covers seven 3CAD part categories under clean, low-light and blurred captures. It
> does not cover other datasets or degradations, and the RL agent has not been
> trained. [REPORT.md](REPORT.md) gives the evidence, including what did not pass.

![The ActiveVision application sending an unsure decision to review](docs/images/app_review.png)

## Use the confirmed policy

The deployable policy recognises the capture condition, restores only when its table
says so, looks at 128 px, looks again at 512 px when unsure, and sends decisions below
its confidence threshold to a person. On the hold-out it decided 73.5% of captures
automatically with 8.5% of those wrong, in about 10 ms per capture on an RTX 4050.
It misses defects more often than it raises false alarms: read
[the limits](docs/DEPLOYMENT.md#limits-of-the-claim) before relying on it, and inspect
critical parts with `--critical`, which sends every NORMAL to a person.

Export the policy from its sealed research artifacts. This refuses unless the seal
still verifies and the recorded confirmation authorised deployment:

```bash
activevision export-bundle outputs/deploy/cad3_g5
```

Inspect one image, or a folder:

```bash
activevision inspect part.png --category Copper_Stator
```

```bash
activevision inspect parts/ --category Copper_Stator --csv results.csv --audit audit.jsonl
```

Record what a person found, as labelled data for a later design:

```bash
activevision review part.png --category Copper_Stator --label anomalous
```

Open the desktop application:

```bash
activevision gui
```

Convert the bundle for ONNX Runtime, then build the Windows application on it
(`dist/app/ActiveVision/ActiveVision.exe`, no PyTorch inside; `--runtime torch` builds
the GPU version):

```bash
activevision export-onnx outputs/deploy/cad3_g5 outputs/deploy/cad3_g5_onnx
```

```bash
py -3.14 packaging/build_exe.py
```

Check the environment against the lock, and back up the sealed files git does not
hold, to another disk:

```bash
py -3.14 -I -m activevision.repro check
```

```bash
py -3.14 -I -m activevision.repro backup E:/ActiveVision-backup
```

[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) covers the bundle, the application, the audit
log and the limits of the claim. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) shows how
research and deployment are wired together.

## Environment

Use `py -3.14` for everything. It is the only interpreter here with CUDA torch;
bare `python` resolves to a 3.13 shim with no torch.

| | |
|---|---|
| GPU | RTX 4050 Laptop, 6141 MiB |
| Python | 3.14.2 |
| torch | 2.10.0+cu128 / torchvision 0.25.0 |
| RL | stable-baselines3 2.9.0, sb3-contrib 2.9.0, gymnasium 0.29.1 |
| Backbones | torchvision + timm 1.0.24 |
| Restoration | spandrel 0.4.2 (Tier 2), diffusers 0.37.1 (Tier 3) |

```bash
py -3.14 -m pip install -e ".[rl,restoration,dev]"
```

`lock-windows-cuda.txt` pins the exact package set the confirmed policy and its
deployment run on; `py -3.14 -I -m activevision.repro check` compares this machine
with it.

## Layout

| Path | What it is |
|---|---|
| `src/activevision/crops.py` | Crop/zoom grid shared by the oracle and RL action space, so both use the same measured ceiling. |
| `src/activevision/data/` | MVTec reader, supervised re-split, CutPaste positives, five-axis degradation |
| `src/activevision/models/` | Backbone factory (MobileNetV3-Small default; ResNet18 / ViT-S / DeiT-S ablations) and the binary classifier |
| `src/activevision/rl/` | Action space, reward, Gymnasium env, PPO, batched-inference seam |
| `src/activevision/restoration/` | Tier 1 classical, Tier 2 spandrel, Tier 3 distilled latent diffusion, consistency scorer, gating |
| `src/activevision/decision/` | The frozen gate, the protocol, selective thresholds and the earlier VOI policies |
| `src/activevision/experiments/` | One runner per experiment, from the MVTec baselines to the VisA, MPDD and 3CAD designs |
| `src/activevision/experiments/cad3_g*.py` | The pre-registered 3CAD designs; g5 is the confirmed one. Sealed: never edited. |
| `src/activevision/deploy/` | Deployment: the hash-verified bundle, its ONNX conversion, the inspector on either runtime, the review log, the `activevision` command and the desktop application |
| `src/activevision/repro.py` | The environment lock and the backup, verify and restore of the sealed files |
| `packaging/` | Builds the Windows application |
| `scripts/` | Preflight checklist, synthetic data, backbone benchmark |

## Data and licences

No dataset is included, and none is downloaded by this project's code.

| dataset | terms | used for |
|---|---|---|
| MVTec AD | CC BY-NC-SA 4.0: non-commercial, with attribution | the first phases |
| MPDD | CC BY-NC-SA 4.0 | the m1 restoration experiment |
| VisA | see the dataset's own terms | the re-inspection experiments |
| 3CAD (Yang et al., AAAI 2025) | **the authors state no licence** | the confirmed g5 policy |

Because 3CAD has no stated licence, everything derived from it is for research and
demonstration only until its authors say otherwise:
- the g5 weights in the deployment bundle;
- the sample images `export-bundle` copies into the bundle (`--samples 0` leaves them
  out);
- the two screenshots in `docs/images/`, which each show one 3CAD image.

Do not share the bundle or the application folder outside that use, and do not make
this repository public with those screenshots, without the authors' permission. This
project's own code has no licence file yet; that choice is the owner's.

## Research: running the earlier phases

These commands belong to the MVTec phase that came before the gate. The 3CAD designs
are run stage by stage, as their specs in `docs/superpowers/specs/` describe.

```bash
py -3.14 scripts/make_synthetic_data.py
```

```bash
py -3.14 scripts/preflight.py --config configs/step1_oracle.yaml
```

```bash
py -3.14 -m activevision.experiments.defect_stats --dataset-root outputs/synthetic_mvtec
```

```bash
py -3.14 -m activevision.experiments.train_baseline --config configs/step1_oracle.yaml
```

```bash
py -3.14 -m activevision.experiments.oracle_crop --config configs/step1_oracle.yaml
```

```bash
py -3.14 -m activevision.rl.train_ppo --config configs/step2_ppo.yaml --authorize-training
```

```bash
py -3.14 scripts/benchmark_backbones.py --batch-size 1
```

```bash
py -3.14 -m pytest tests/ -q
```

### Pre-training evidence gate

The expensive MVTec policy sweep uses a gate. The default command completes
the artifact-aware fixed-baseline matrix, corrected consistency experiments,
unified action ledger, source-grouped calibration splits, calibrated
risk-coverage evaluation, VOI feature audit, dependency checks,
real-checkpoint inference, and VRAM checks. It also freezes budgets and
go/no-go rules. With explicit training authorization it fits the small VOI
estimator first and evaluates the frozen held-out, category-held-out, and
seed-held-out gates. PPO remains blocked until the VOI policy beats STOP and
the paired tuned cascade, reduces harmful restoration calls, and shows
measured sequential-oracle headroom. Abstention is a separate, stricter
deployment gate: it can block autonomous use without suppressing the research
fit needed to evaluate the controller. A passing research gate
starts the six-setting PPO pilot and evaluates the two best settings across
categories before any Pareto run.

On Windows, start or resume that sequence with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pretraining_protocol.ps1
```

Progress is written atomically to `outputs/protocol/STATUS.json`; each stage has
its own log in the same directory. Training outputs are also incremental, so
rerunning the command resumes completed baseline cells, tuning settings, and
Pareto points instead of discarding them.

That command performs inference-only evaluation and stops at
`READY_FOR_TRAINING`. It never starts PPO implicitly. After reviewing
`outputs/mvtec/pretraining_readiness.json`, training requires an explicit flag:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pretraining_protocol.ps1 -StartTraining
```

## Configs

| File | Purpose |
|---|---|
| `configs/step1_oracle.yaml` | Real Step 1 run. Requires pretrained weights; fails loudly without them. |
| `configs/step1_plumbing.yaml` | Plumbing verification with random weights; result rows use `weights_source=random`. |
| `configs/step1_vit_s.yaml` | ViT-S backbone ablation. |
| `configs/step2_ppo.yaml` | PPO policy. |
| `configs/step2_ppo_vit_s.yaml` | PPO with the ViT-S backbone. |
| `configs/mvtec.yaml` | Frozen five-category MVTec evaluation protocol. |
| `configs/mvtec_hard.yaml` | Severity-4 PPO protocol used only after the learning gate. |

## Things that will bite you

**MVTec AD is not included.** It is registration- and licence-gated and cannot
be fetched through this project. `scripts/make_synthetic_data.py` produces a
layout-compatible stand-in. Point `dataset_root` at the real data when you have
it; the code does not need changes.

**MVTec ships no positive training images.** `train/` is normal-only. The code
constructs a supervised split from a stratified re-split of `test/` plus
CutPaste positives and writes it to a manifest. Numbers under this protocol are
**not** comparable to unsupervised MVTec AUROC leaderboards. Say so in the writeup.

**MVTec images are clean.** There is nothing to restore, which is why the
degradation protocol exists; without it the Tier 2/3 branch has no input
distribution to act on. See §2.1 of the design doc.

**Do not install `realesrgan` or `basicsr`.** `basicsr` fails its wheel build on
Python 3.14, and its source imports `torchvision.transforms.functional_tensor`,
removed in torchvision 0.17+. Tier 2 uses `spandrel`.

**Tier 2 is feed-forward on purpose.** Making it a latent diffusion model too
would collapse the price gradient, leave the escalation ladder with one rung,
and make the RL problem degenerate. Tier 3 is the only LDM rung.

**Pretrained weights fail loudly.** A silent fall back to random init would
produce plausible accuracy numbers and invalidate the comparison. Set
`pretrained: false` for a random-weights run; result rows record `weights_source`.

## Measured on this card

`scripts/benchmark_backbones.py`, fp16, 224px. Two results contradict the
parent spec's §4 assumptions and should be re-measured on the final hardware
before the backbone choice is written up:

| Backbone | Params | ms/img @ batch 1 | ms/img @ batch 8 | VRAM |
|---|---|---|---|---|
| MobileNetV3-Small | 0.93M | 6.13 | 0.68 | 8 MiB |
| ResNet18 | 11.18M | **2.52** | **0.44** | 47 MiB |
| ViT-S/16 | 21.67M | 7.04 | 0.82 | 88 MiB |
| DeiT-S/16 | 21.67M | 7.12 | 0.82 | 88 MiB |
| ViT-B/16 | 85.80M | 8.70 | 3.88 | 341 MiB |

1. **ResNet18 is ~2.4x faster than MobileNetV3-Small at batch 1**, not slower.
   MobileNetV3's depthwise convolutions are kernel-launch-bound rather than
   FLOP-bound on a modern GPU, so its parameter count does not predict its
   latency. The spec's "cheap default" argument still holds, but it picks the
   wrong model on this hardware.
2. **ViT-S is only ~1.15x slower than MobileNetV3-Small at batch 1**, not "far
   slower". The projected training-hours gap over 1M RL steps is 1.70 h versus
   1.96 h. The ViT-S ablation costs less to run than §4
   assumes. VRAM is not the constraint either.
3. **Batching is worth ~9x** on MobileNetV3-Small (6.13 → 0.68 ms/img). This is
   the strongest argument for the batched `ViewPredictor` in §10.1.
   `activevision.rl.inference` isolates that interface.

## ActiveVision-VOI decision layer

The next phase treats each crop, resolution change, and restoration call as a
counterfactual action with measured utility. It preserves the existing detector,
action space, cascade, oracle, restoration stack, and PPO environment.

Build the resumable validation ledger without training:

```powershell
py -3.14 -m activevision.experiments.action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.evaluate_action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.unify_action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.paired_cascade --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.sequential_oracle --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.split_consistency --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.audit_voi_model --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.freeze_voi_protocol --config configs/mvtec.yaml
```

The VOI command fits no model by default. Fitting requires both `--fit` and
`--authorize-training`; it uses development rows and reports calibration,
test, category-held-out, and seed-held-out metrics. The evaluator ranks only
affordable actions and records action mix, harmful-action rate, restoration
coverage, utility gain over STOP, and action-ranking regret.

The fitted MVP estimator has separate nonlinear utility and harm heads. The
harm head is trained only on development targets. A fail-closed cutoff is then
chosen only on the resident-hardware calibration split by maximizing utility
subject to a 95% one-sided harmful-action bound; STOP remains available at
every cutoff. The saved model contains both heads, the frozen cutoff, and its
calibration evidence. Test labels never participate in cutoff selection.

`scripts/voi_decide.py` is the deployable inference boundary. It verifies the
model, audit, frozen-ledger, protocol, and feature-schema hashes; rejects
target-only fields; filters unaffordable and harm-unsafe actions; and emits a
complete candidate-level explanation with STOP as the mandatory fallback.
Every frozen-test model evaluation is appended to
`artifacts/voi_evaluation_attempts_v4.json`. Reuse of the same population is
automatically labelled `corrective`, never silently presented as confirmatory.

After fitting, `activevision.experiments.evaluate_voi_gate` binds the model,
ledger, paired cascade, sequential oracle, and rules to the hashes in
`voi_protocol_v4.json`. A missing oracle or failed research check blocks PPO.
An unsupported abstention threshold is reported independently as
`deployment_authorized: false`.

### Version 5 research cycle (confirmation required)

The v5 path is an additive research extension; it does not rewrite the frozen
v4 evidence. It retains STOP-relative squared-error regression as the baseline
and adds a within-state pairwise logistic ranking experiment. Both omit category
identity and share a decision rule: STOP scores exactly zero, and another action
must be affordable, pass the harm cutoff, and have strictly positive advantage.
Pairwise scores are preference scores, not utility estimates.

Model contract revision 3 fits the harm predictor on development data and freezes
it. Calibration sources are deterministically divided into disjoint halves. The
first half calibrates that same predictor using the maximum residual per source
and the finite-sample conformal order statistic. The second selects a cutoff from
a fixed grid using simultaneous Hoeffding bounds, with a union correction for
all thresholds searched. Risk averages states within each source, then weights
sources equally; duplicated seeds do not increase the independent sample count.
Insufficient evidence selects STOP. These bounds assume independent/exchangeable
source groups and do not guarantee safety under arbitrary external domain shift.
The legacy cross-fit residual heuristic is not a conformal guarantee.

The trainer rejects frozen artifacts whose model contract differs from runtime.
If a previous v5 artifact exists, freeze to a new versioned filename and pass it
through the trainer's --frozen-protocol option; existing artifacts stay immutable.

Before v5 fitting, register at least 100 unique files from a genuinely external
dataset. The freezer verifies every file's SHA-256 digest and rejects MVTec AD
dataset IDs or any source hash already recorded in the ledger:

```powershell
py -3.14 -m activevision.experiments.freeze_voi_protocol_v5 `
  --confirmation-manifest path/to/external_confirmation.csv `
  --exposure-record path/to/acquisition_exposure.json
py -3.14 -m activevision.experiments.train_voi_v5
```

The second command is audit-only by default. Actual fitting requires both
`--fit --authorize-training`. It verifies that the frozen protocol binds the
exact config and ledger, records zero legacy-test/confirmation rows used, and
leaves `publication_claim_authorized: false` until the frozen external
population is evaluated once. The required CSV columns are defined in
`configs/voi_confirmation_manifest.schema.json`.

The canonical runner supports `-VOIVersion 5`. Its default v5 stage validates
features, targets, state/action uniqueness, source split isolation, budgets,
and nested-fold sizes without fitting. Final model selection uses a separate
grouped search across development data; outer-fold results are reporting only.
The inference loader routes by frozen schema and shares the v5 action selector
with offline scoring and calibration. See [the v5 workflow](docs/VOI_V5_WORKFLOW.md)
for external evidence sealing, resumable generation, and paired evaluation.

For the MVP, generative restoration is available only from the initial
full-frame state because that is the intervention represented in the frozen
counterfactual data. Sequential restoration, review as a controller action,
and VOI-guided imitation initialisation remain explicit research extensions;
they are not deleted or presented as already implemented.

Create or verify the release-ready artifact inventory without including MVTec
source images:

```powershell
py -3.14 scripts/pretraining_artifact_bundle.py manifest
py -3.14 scripts/pretraining_artifact_bundle.py verify
py -3.14 scripts/pretraining_artifact_bundle.py manifest --profile voi-postfit
py -3.14 scripts/pretraining_artifact_bundle.py verify --profile voi-postfit
```

`archive` creates a versioned ZIP after license review. `restore` refuses to
overwrite existing artifacts and verifies every SHA-256 hash after extraction.

The evaluator labels its result `oracle_ceiling_not_implementable`. A deployable
greedy policy requires a predicted utility fitted and evaluated on disjoint
groups. `activevision.decision.voi` rejects label-derived utility as a policy
score unless the caller requests an oracle.

Fit an abstention threshold on the frozen calibration partition and score it on
the separate test partition:

```powershell
py -3.14 -m activevision.experiments.risk_coverage `
  --input outputs/mvtec/consistency_test_diffusion.csv `
  --calibration-input outputs/mvtec/consistency_calibration_diffusion.csv `
  --target-risks 0.10 `
  --output-prefix outputs/mvtec/risk_coverage_diffusion_calibrated
```

The command rejects one file serving both roles. See
[the ActiveVision-VOI design](docs/superpowers/specs/2026-08-29-activevision-voi-design.md)
for the leakage boundary, decision target, and PPO gate.

## Status

**The implementation and non-training execution path are complete.** Ruff,
the test suite, wheel, and source-package
builds also pass. `READY_FOR_TRAINING` describes infrastructure readiness;
`deployment_status` records whether the frozen abstention target has evidence.
PPO remains behind the explicit training flag and the separate VOI go/no-go
artifact.

[RESULTS.md](RESULTS.md) reports Phase 3 on five real MVTec AD categories, using
real ImageNet weights, real restoration models, and five split seeds. The main
finding is that oracle crop headroom grows as defects get smaller: mean
headroom ranges from 20.0 to 39.4 percentage points, and 74 of 75 kill-check
cells clear the 2-point threshold. These results use a supervised MVTec
re-split, so they are **not comparable to unsupervised anomaly-detection
leaderboards**.

An audit on 2026-08-28 found that the cascade, PPO, and consistency paths were
not applying the fitted checkpoint calibration. The bug is fixed, and the
cascade, full A–E matrix, diffusion consistency experiment, and stochastic
ablation have all been regenerated with protocol hashes and clean provenance.
Baseline A, oracle headroom, degradation scaling, split balance, and calibration
results were unaffected.

The evidence includes positive and negative results:

- The corrected tuned cascade matches full-image accuracy within 0.2 points
  while reducing mean cost from 1.0 to 0.891.
- Corrected diffusion consistency recalls 13.5% of errors at its binary
  threshold and is **not established**; the stochastic ablation is stronger but
  also misses its recall gate.
- The corrected Pareto F-vs-G sweep and policy-to-oracle gap require PPO
  training, so this report makes no claim about them.
- `toothbrush` has only 12 test images, so its result is reported as
  underpowered.

For the exact measurements, limitations, and provenance, read
[RESULTS.md](RESULTS.md). For the next reproducible steps and the local-artifact
inventory, read [RESUME.md](RESUME.md).

A separate supervised VisA experiment extends the decision layer. Its joint policy
v1 failed fresh calibration, and v2 is frozen on development data only, so neither
is certified. See [the VisA workflow](docs/VOI_VISA_WORKFLOW.md).
