# ActiveVision — Step 1 Design: Baseline Classifier, Degradation Protocol, and Oracle-Crop Kill Check

**Date:** 2026-08-19
**Status:** Approved (design), pending implementation
**Scope:** Step 1 of the MVP+ build order only (parent spec §9.1). Steps 2–6 are out of scope for this document.

---

## 1. Purpose

Produce the go/no-go number that decides whether ActiveVision is worth building.

The parent spec (`ActiveVision_MVP_Plus_Spec.md` §9.1) requires a baseline CNN plus an "oracle-crop sanity check" to "kill the project early if there's no headroom." That check is named but never defined. This document defines it, and defines the two prerequisites that risk analysis showed must exist before it can be run honestly.

Step 1 is complete when we can state, per category and per degradation severity:

> A perfect policy over the agent's actual discrete action space would achieve X% accuracy, versus Y% for full-image inference at matched compute. Headroom = X − Y.

If headroom is approximately zero across all categories and severities, the project is killed here, cheaply.

---

## 2. Risk analysis that shaped this design

Applying Fischbach & Walsh (Cell, 2024) risk scoring (1 = very likely true, 5 = very unlikely), ordered by time-to-test:

| # | Assumption | Type | Risk | Time to test |
|---|---|---|---|---|
| A7 | Real-ESRGAN / SD-Turbo run on py3.14 + torch 2.10 | Technical | 2 | hours |
| A1 | MVTec AD supports the supervised defect/no-defect framing | Design | 4 | hours |
| A2 | Crop/zoom has accuracy headroom over full-image inference | Reality | 3 | 1–2 days |
| A6 | 6 GB VRAM fits the full pipeline | Technical | 2 | days |
| A4 | Restoration improves classification on the chosen data | Reality | 5 | ~1 week |
| A5 | Multi-seed disagreement correlates with prediction error | Reality | 3 | after A4 |
| A3 | PPO beats a tuned early-exit cascade (Baseline E) | Technical | 4 | weeks |

Two findings changed the build order.

### 2.1 A4 — parent spec §3 and §8 contradict each other

MVTec AD consists of clean, evenly-lit, high-resolution studio photographs. There is no degradation present to restore. On that data, Tier 2 (Real-ESRGAN) and Tier 3 (distilled diffusion) can only do nothing or hallucinate detail. §7.5 ("does the learned policy differ by image-quality regime?") has no quality regimes to differ across.

The gated-restoration branch — the parent spec's one deliberate scope increase, and the thing §1 names as the actual contribution — is therefore premised on an input distribution the chosen dataset does not contain.

**Resolution: a calibrated degradation protocol (§4.3).** Synthetically degrade images along blur / downsample / sensor-noise / JPEG / low-light axes at severity 0–5, following the common-corruptions methodology of Hendrycks & Dietterich (ImageNet-C). This:

1. Gives restoration something real to recover — A4 drops from risk 5 to risk 2.
2. Retains the clean original as ground truth, so recovery-versus-hallucination is measurable **directly**, not only through the consistency proxy.
3. Makes degradation severity a controlled independent variable, converting §7.5 from a hoped-for emergent behaviour into a designed experiment.
4. Allows the §3 consistency signal to be validated against ground truth — upgrading it from "we propose a reliability heuristic" to "we propose one and can characterise when it is correct." This is what §6 requires to make the contribution real rather than decorative.

The degradation module is a Step 1 dependency because the oracle check must be run at multiple severities, not only on clean images.

### 2.2 A1 — MVTec ships no supervised training set

MVTec AD's `train/` split contains **only normal images**; it is an unsupervised anomaly-detection benchmark. `test/` contains both classes but is small (roughly 100 images per category). The parent spec's supervised binary classifier has no training set as the dataset ships.

**Resolution (§4.2):** stratified re-split of `test/` into train/val/test, augmented with CutPaste/DRAEM-style synthetic defects pasted onto `train/good` images. Both techniques are standard and citable.

This protocol makes our numbers non-comparable to published unsupervised image-level AUROC leaderboards. That must be stated explicitly in the writeup, with an unsupervised reference number reported alongside for context.

### 2.3 The oracle-crop check must not leak masks

The tempting definition — crop centred on the ground-truth defect mask — is wrong. It leaks mask information for positive images, provides no comparable rule for negatives, and measures the ceiling of a policy that cannot exist.

**Correct definition (§6.4):** best-of-N over the agent's actual discrete action grid. Enumerate the exact crop/zoom presets the RL agent will receive (parent spec §2), classify every crop, and take the oracle-best per image. No mask leakage, symmetric treatment of both classes, and it measures the ceiling of the *implementable* action space. Mask-centroid oracle is reported alongside as a loose upper bound only, clearly labelled as unachievable.

### 2.4 Headroom is category-dependent by construction

Small defects on large images (`screw`, `hazelnut`, `pill`, `transistor`) should show headroom; full-field texture defects (`carpet`, `wood`, `grid`) should show close to none. Evaluating a single category could kill a viable project or greenlight a dead one.

**Resolution:** Step 1 first computes defect-area fraction per category from the ground-truth masks (§6.1), then runs the oracle check on approximately four categories chosen to span that spectrum.

---

## 3. Environment (verified 2026-08-19)

| Item | Value |
|---|---|
| GPU | NVIDIA RTX 4050 Laptop, 6141 MiB |
| Driver | 610.62 |
| Python | 3.14.2 (`py -3.14`), the CUDA-enabled interpreter |
| torch | 2.10.0+cu128, `torch.cuda.is_available()` is True |
| torchvision | 0.25.0+cu128 |
| Present | gymnasium 0.29.1, diffusers 0.37.1, transformers 5.2.0, opencv 4.13, tensorboard 2.20, wandb 0.25, scikit-learn 1.8, pytest 9.0, matplotlib, pandas, seaborn |
| To install | stable-baselines3 2.9.0 — verified to resolve on 3.14 with **zero** new dependencies |

**Known future blocker (Step 4, recorded now):** the PyPI `realesrgan` and `basicsr` packages import `torchvision.transforms.functional_tensor`, removed in torchvision 0.17+. They will not run on 0.25. Tier 2 must instead load Real-ESRGAN weights through `spandrel`, or vendor the RRDBNet architecture directly. Not a Step 1 concern; recorded so it is not rediscovered late.

**Platform note (Step 2, recorded now):** Windows multiprocessing uses spawn, not fork. Every `SubprocVecEnv` worker re-imports torch independently. This makes the parent spec §10.1 "one model per process" trap materially worse here, and reinforces the shared batched-inference design that section recommends.

---

## 4. Data layer

### 4.1 Dataset access

`MVTecDataset` reads the standard on-disk layout:

```
<root>/<category>/train/good/*.png
<root>/<category>/test/good/*.png
<root>/<category>/test/<defect_type>/*.png
<root>/<category>/ground_truth/<defect_type>/*_mask.png
```

MVTec AD is registration- and licence-gated and is not present locally. Until it is downloaded, `data/synthetic.py` generates a directory tree **byte-compatible with that layout**, using procedurally-placed defects with matching masks. Every test and the entire preflight path runs against it today. Switching to real data changes one config path and no code.

### 4.2 Supervised re-split protocol

1. `test/` is split, stratified by defect type, into train/val/test at 60/20/20 with a fixed seed.
2. Positives are augmented with CutPaste/DRAEM-style synthetic defects pasted onto `train/good` images, with generated masks, at a configurable ratio.
3. `train/good` images not consumed by augmentation supply additional negatives.
4. The split manifest is written to disk as JSON, so every downstream experiment uses an identical split and results are reproducible without re-deriving it.

Labels are binary: `0 = good`, `1 = defective`. Defect *type* is retained as metadata for stratification and per-type reporting, not as a target.

### 4.3 Degradation protocol

`data/degrade.py` provides five independent corruption axes, each parameterised by integer severity 0–5, where 0 is identity:

| Axis | Implementation |
|---|---|
| `blur` | Gaussian blur, sigma increasing with severity |
| `downsample` | bicubic down then up, scale factor decreasing with severity |
| `noise` | additive Gaussian plus Poisson shot noise, sensor-like |
| `jpeg` | JPEG re-encode, quality decreasing with severity |
| `lowlight` | gamma/exposure reduction plus signal-dependent noise |

Contract, enforced by tests:

- Deterministic given `(image, axis, severity, seed)`.
- Severity 0 is exactly the identity function.
- Monotone: PSNR/SSIM against the clean original decreases monotonically in severity, per axis.
- Output dtype, shape, and value range match the input.

The clean original is always retained alongside the degraded image, since it is the ground truth that makes the §3 consistency validation possible.

---

## 5. Model layer

`models/backbone.py` is a factory returning an ImageNet-pretrained feature extractor plus its embedding dimension, for:

- `mobilenetv3_small` — **default**, per parent spec §4. A cheap per-step cost is what gives the cost-aware agent something to economise against.
- `resnet18`
- `vit_s` / `deit_s` — for the §4 backbone ablation, not as a default swap.

`models/classifier.py` adds a binary head and provides the training loop, mixed-precision inference, and a batched `predict(images) -> (logits, confidence, embedding)` entry point.

That triple is the exact observation the Step 2 RL environment consumes. The environment will be a stateful wrapper over this call, never a reimplementation of it.

---

## 6. Experiments

### 6.1 `defect_stats.py` — category selection

Computes, per category, the distribution of defect-area fraction (defect mask area divided by image area) from the ground-truth masks. Output: a table and a plot. Used to select approximately four categories spanning the spectrum from small-localised to full-field defects.

Runs before anything else and requires no model.

### 6.2 `train_baseline.py` — Baseline A

Trains the full-image classifier at fixed input resolution (224x224 default). Reports accuracy, macro-F1, AUROC, and ECE on the held-out test split, per category and per degradation severity.

Records measured compute cost per image (FLOPs estimate, wall-clock latency, peak VRAM). This is the denominator for every matched-budget comparison later, so it is measured, not assumed.

Its final number seeds the §8 regression guard.

### 6.3 `crops.py` — the shared action grid

Pure functions, no torch. Defines the discrete crop/zoom presets of parent spec §2 (four quadrants times two zoom levels, configurable), mapping `(preset_id, image_shape) -> crop box`.

**This module is deliberately shared** between the oracle experiment and the Step 2 RL environment. The ceiling measured in Step 1 is therefore exactly the ceiling of the action space the agent is later given. Boundary behaviour (clamping at image edges, minimum crop size) is defined here once and tested here once.

### 6.4 `oracle_crop.py` — the kill check

For each image, at each degradation severity:

1. Enumerate every preset in the §6.3 grid.
2. Classify each resulting crop with the Baseline A model.
3. **Oracle-best (headline):** select the crop whose prediction is correct, if any exists; otherwise the most confident. Accuracy under this selection is the achievable ceiling.
4. **Best-confidence (reference):** select the most confident crop regardless of correctness. This is a realistic non-oracle heuristic, and it brackets the gap the RL agent must close.
5. **Mask-centroid oracle (loose upper bound only):** crop centred on the ground-truth defect centroid for positives. Reported but explicitly labelled unachievable and mask-leaking; for negatives a random crop is used, and this asymmetry is stated.

Compute cost of the N-crop pass is recorded, so headroom can be reported at matched budget rather than only at matched accuracy.

**Output:** headroom table (category by severity), plus the headline plot of accuracy versus compute budget with Baseline A, best-confidence, and oracle-best as three curves.

**Decision rule, stated in advance to avoid post-hoc rationalisation:** if oracle-best exceeds Baseline A by less than 2 percentage points on every category and every severity, the crop/zoom premise has no headroom, and the project is killed or redirected at this point.

---

## 7. Cross-cutting concerns

**Configuration.** YAML configs under `configs/`, validated at load with fail-fast errors. No magic numbers in experiment scripts.

**Determinism.** A single `set_seed(seed)` threads through python-random, numpy, and torch, and sets deterministic cuDNN. Per parent spec §11.3 item 7, no module may use the global NumPy random state — this silently breaks under `SubprocVecEnv` on Windows in Step 2. Enforced by test.

**VRAM.** A guard reports `torch.cuda.memory_allocated` and `memory_reserved` before and after each experiment phase, and fails loudly rather than OOMing mid-run.

**Logging.** TensorBoard from step 0, per parent spec §11.3 item 6.

---

## 8. Testing (parent spec §11, adopted in full)

**Unit tests** (`tests/`, fast, run constantly):

- `test_crops.py` — every preset yields an in-bounds box; boundary clamping at all four edges; minimum crop size respected; preset count matches config; determinism.
- `test_degrade.py` — severity 0 is identity; determinism under fixed seed; PSNR/SSIM monotone decreasing in severity per axis; dtype, shape, and range preserved.
- `test_metrics.py` — accuracy, macro-F1, AUROC, and ECE asserted against hand-computed values on small fixed arrays. ECE in particular is easy to get subtly wrong, and it never crashes when it is.
- `test_data.py` — synthetic generator emits the MVTec layout contract; re-split is stratified, reproducible, and leaks no image across splits; label mapping is correct.
- `test_determinism.py` — no module touches global NumPy random state.

**Integration test:** end-to-end run of synthetic data through degrade, crop grid, backbone, and metrics on a handful of images, on both CPU and CUDA.

**`scripts/preflight.py`** — parent spec §11.3 checklist as a runnable script. Checks that do not yet apply at Step 1 (`check_env`, parallel-env VRAM) are reported as **SKIPPED with a reason**, never silently omitted, so the same script grows into Step 2 without losing coverage.

**Regression guard** (parent spec §11.4): once Baseline A has a number, a test reproduces it from a fixed checkpoint and seed, so later Tier 2/3 plumbing cannot silently move it.

---

## 9. Repository layout

```
D:\Activition\
  pyproject.toml
  README.md
  configs/
    step1_oracle.yaml
  src/activevision/
    __init__.py
    seeding.py
    vram.py
    crops.py
    metrics.py
    data/
      __init__.py
      mvtec.py
      synthetic.py
      degrade.py
      splits.py
    models/
      __init__.py
      backbone.py
      classifier.py
    experiments/
      __init__.py
      defect_stats.py
      train_baseline.py
      oracle_crop.py
  tests/
    test_crops.py
    test_degrade.py
    test_metrics.py
    test_data.py
    test_determinism.py
    test_integration.py
  scripts/
    preflight.py
  docs/superpowers/specs/
```

---

## 10. Explicitly out of scope for Step 1

RL environment, PPO, the early-exit cascade baseline (E), any restoration tier, the consistency scorer, `SubprocVecEnv`. These are Steps 2–6 of the parent spec and get their own specs.

The degradation module is built now **only** because the oracle check depends on it. Nothing that consumes restoration is built in Step 1.

---

## 11. Success criteria

1. `pytest` passes; `scripts/preflight.py` reports all applicable checks green and names its skips.
2. `defect_stats.py` produces the per-category defect-area table.
3. `train_baseline.py` produces Baseline A numbers across categories and severities, with measured compute cost, and seeds the regression guard.
4. `oracle_crop.py` produces the headroom table and the accuracy-versus-compute plot.
5. A written go/no-go call against the §6.4 decision rule.
