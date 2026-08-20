# ActiveVision — Phase 2 Design: Making the Results Trustworthy

**Date:** 2026-08-20
**Status:** Approved (design), pending implementation
**Scope:** Everything needed to turn the current synthetic-data study into defensible numbers. MVTec AD itself is out of scope — it is licence-gated and blocked on the user.

---

## 1. Why this phase exists

Phase 1 built the whole spec: all seven baselines, all three restoration tiers, the
consistency signal, and a full experiment suite. 316 tests pass and every stage runs.

But three things make the current numbers untrustworthy, and one of them is worse
than previously reported:

1. **Baseline G — the proposed system — has never used real restoration models.**
   `pareto_sweep.make_restorers()` supplies `ClassicalRestorer` as Tier 2 and
   `StochasticClassicalRestorer` as Tier 3. Real-ESRGAN and SD-Turbo both work
   and are calibrated, but only `consistency_experiment` and
   `calibrate_tier_costs` use them. **Every F-versus-G conclusion so far rests
   on a sharpener standing in for a deblurrer**, which is exactly the
   substitution most likely to produce a false negative for restoration.
2. **Every result carries `weights_source=random`.** `download.pytorch.org` is
   unreachable, so backbones train from scratch. `timm` reaches ImageNet weights
   through HuggingFace, which *does* work — this is a routing decision, not a
   blocked download.
3. **Single seed throughout.** No result has an error bar, so no difference
   between methods is known to exceed noise.

## 2. Ordering, and why it is forced

The three items are not independent:

- Pretrained backbones change the classifier, and **every** downstream number
  depends on the classifier.
- Baseline G's restorers act on views the classifier scores, so G must be
  evaluated against the final classifier.
- Seed repeats multiply whatever exists, so they must come last or be paid twice.

Therefore: **backbones → restorers → seeds.** Any other order re-runs work.

---

## 3. Item 1 — Pretrained backbones, with difficulty calibration

### 3.1 The routing change

`_build_timm` already exists and ViT-S already uses it. Move the CNNs onto the
same path:

| name | current | becomes | embedding dim |
|---|---|---|---|
| `mobilenetv3_small` | torchvision `mobilenet_v3_small` | timm `mobilenetv3_small_100.lamb_in1k` | **576 → 1024** |
| `resnet18` | torchvision `resnet18` | timm `resnet18.a1_in1k` | 512 (unchanged) |

Both names verified against `timm.list_pretrained`, and both confirmed to load
genuinely pretrained weights (first-layer statistics differ from random init).
`vit_b_16` stays on torchvision; it is a reference point, not a working backbone.

**MobileNetV3-Small's embedding width changes, 576 to 1024.** timm's
`num_classes=0` pooling keeps the 1024-wide `conv_head` that torchvision's
`classifier = Identity()` discarded. Consequences, none blocking but all real:

- the registry entry must record 1024, or the classifier head is built wrong;
- existing `baseline_*.pt` checkpoints will not load into the new backbone —
  acceptable, since this phase retrains everything anyway, but the committed
  checkpoint under `checkpoints/` becomes historical and must be labelled so;
- the RL observation grows from 586 to 1034 floats, so previously trained PPO
  policies (`ppo_*.zip`) also become unloadable against the new env.

`create_backbone` already returns `weights_source`, so results tables will start
reading `pretrained` without further change.

### 3.2 The saturation risk, and the calibration that answers it

SmallCNN from scratch already scores 0.99 on clean synthetic data. A pretrained
ResNet18 will very likely saturate at ~1.00 across *all* severities. If every
method ties at ceiling, the comparison measures nothing, and "publishable
numbers" would in fact be uninformative ones.

So this item is not complete until the task is known to discriminate.

**Calibration procedure**, run immediately after retraining Baseline A:

1. Compute Baseline A accuracy on clean data, averaged over categories.
2. If it lies in **[0.75, 0.92]**, the task discriminates. Stop.
3. Otherwise harden the synthetic generator and regenerate:
   - reduce `_MAX_AREA_FRACTION` in `cutpaste.py` (currently 0.05),
   - reduce the paste brightness shift (currently 35–90) and colour jitter,
   - both move monotonically toward "harder", so a bisection on a single
     difficulty scalar is sufficient.
4. Repeat at most 4 times. If no setting lands in band, **stop and report
   saturation as the finding**: a pretrained backbone solves the synthetic task,
   and only MVTec AD can discriminate between methods.

The band is chosen so Baseline A has headroom both up (methods can beat it) and
down (degradation can hurt it). A single difficulty scalar keeps the search
one-dimensional and reproducible.

**This changes the dataset**, so manifests and the §11.4 reference must be
regenerated, and `RESUME.md`'s regeneration command must be updated to match.

---

## 4. Item 2 — Real restorers in baseline G

### 4.1 The change

`make_restorers()` becomes config-driven rather than hardcoded:

| tier | real | stand-in (kept as ablation) |
|---|---|---|
| 1 | `ClassicalRestorer()` | unchanged — it was always real |
| 2 | `SuperResolutionRestorer(weights/RealESRGAN_x4.pth)` | `ClassicalRestorer(("unsharp","bilateral"))` |
| 3 | `DiffusionRestorer(sd-turbo, keep_resident=True)` | `StochasticClassicalRestorer()` |

The stand-ins stay reachable by config so the existing results remain
reproducible and the comparison "real restorer versus sharpener" becomes a
documented ablation rather than a silent substitution.

Tier 2 and Tier 3 must be constructed **once per sweep**, not per training
point, or SD-Turbo's ~97 s load is paid on every point of the curve.

### 4.2 Three pricings, because the honest price makes the question vanish

Measured Tier 3 cost is 16,180 forward passes load-swapped, ~326 resident. At
either price a correctly-priced agent will never invoke Tier 3, so G collapses to
F. That is a *correct* result, and also an uninformative one: it says nothing
about whether restoration would help if it were affordable.

So F-versus-G is run at three Tier 3 prices:

| pricing | Tier 3 cost | question it answers |
|---|---|---|
| `resident` | ~326 passes (measured) | Does restoration pay at its real price, model kept in VRAM? |
| `swapped` | 16,180 passes (measured) | The load-swap-dominated regime spec §4 asks to be reported. |
| `counterfactual` | 1.0 pass (fictional) | **Would restoration help at all if it were free?** |

The counterfactual is the scientifically interesting one — it isolates whether
restoration carries *information*, separately from whether it is affordable — and
must be labelled counterfactual everywhere it appears, in code, CSV column, and
writeup.

### 4.3 Cost control

Random exploration hits Tier 3 on roughly 1/11 of steps. At 20k timesteps that is
~1,800 diffusion calls at ~1.2 s ≈ 36 minutes per curve point. With three
pricings and five cost weights this dominates the phase's runtime, so:

- SD-Turbo stays resident for the whole sweep (`keep_resident=True`),
- VRAM is checked before launch: 2.5 GB SD-Turbo + ~0.1 GB classifier + PPO fits
  in 6141 MiB, but the guard must be explicit rather than assumed.

---

## 5. Item 3 — Seed repeats and error bars

### 5.1 What varies with the seed

The seed must vary **both the split and the model initialisation**. Varying only
initialisation would produce error bars that capture optimiser noise while
hiding the much larger variance from which images land in test — and would
therefore understate uncertainty in exactly the direction that flatters the
results.

So each seed regenerates its own manifest via `build_splits(seed=s)`.

### 5.2 Structure

- Config gains `seeds: [0, 1, 2, 3, 4]`; `seed` remains for single-seed runs.
- Artefacts become per-seed: `manifest_{category}_s{seed}.json`,
  `baseline_{category}_s{seed}.pt`.
- Every results CSV gains a `seed` column; aggregation to mean ± std happens at
  reporting time, never at write time, so raw per-seed rows stay inspectable.
- A shared `aggregate.py` helper does the grouping, so five experiments do not
  each invent their own aggregation.

### 5.3 Consequence for the regression guard

`baseline_a_reference.json` currently holds one accuracy per category. It becomes
per-seed, and `tests/test_regression_guard.py` checks every seed it finds. A guard
that only checked seed 0 would pass while the other four drifted.

---

## 6. Small fixes

- `scripts/tune_ppo.py:195` prints `ppo_best_params.json` but writes
  `ppo_best_params_{category}.json`. An earlier patch did not apply.
- `tune_one` ends with a stray `return 0` whose value is discarded.
- `run_all.py` needs a `--seeds` passthrough once item 3 lands.

---

## 7. Testing

Following the existing pattern — pure logic tested against hand-computed values,
model-dependent behaviour tested for contracts rather than accuracy.

- **Backbone routing**: `mobilenetv3_small` and `resnet18` report source `timm`;
  embedding dims unchanged at 576 and 512; pretrained weights differ from random
  (compare conv1 std, as already done for ViT-S).
- **Difficulty calibration**: the difficulty scalar is monotone — harder settings
  produce smaller mean defect area; the bisection terminates within its iteration
  cap; an out-of-band result after the cap raises rather than looping.
- **Restorer factory**: real and stand-in modes return the declared tiers; Tier 2
  and Tier 3 are constructed once, not per call (assert via a construction
  counter).
- **Pricing**: the three pricings produce three distinct `tier_costs`, and the
  counterfactual is flagged in the emitted rows.
- **Seed plumbing**: distinct seeds produce distinct splits; per-seed manifests do
  not leak across each other; aggregation reproduces a hand-computed mean ± std.
- **Regression guard**: fails when any one seed's Baseline A accuracy moves.

---

## 8. Success criteria

1. No results row reads `weights_source=random` unless deliberately an ablation.
2. Baseline A on clean data lies in [0.75, 0.92], **or** saturation is documented
   as the finding with the calibration attempts recorded.
3. Baseline G runs with Real-ESRGAN and SD-Turbo, at three labelled Tier 3
   pricings.
4. Every headline number carries mean ± std over 5 seeds.
5. `pytest` green; `preflight` green; `run_all` completes.
6. `RESULTS.md` rewritten against the new numbers, with the superseded
   single-seed synthetic results explicitly marked as superseded.

## 9. Explicitly out of scope

- **MVTec AD** — licence-gated, blocked on the user. The point of this phase is
  that swapping the dataset in afterwards is a config change plus a re-run.
- **Reworking the consistency signal.** It is currently NOT ESTABLISHED (fires on
  2.6% of images, misses 85% of errors). Making it a continuous score is a
  separate piece of work with its own risk of a null result, and it should not be
  entangled with a phase whose goal is trustworthiness of existing measurements.
- Hierarchical RL, multi-model tool selection, parametrized actions — future work
  in the parent spec and still not built.
