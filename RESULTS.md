# ActiveVision: Results (Phase 3)

> **Reproducibility correction, completed 2026-08-28.** An audit found
> that the cascade, PPO, and consistency entry points loaded calibrated
> checkpoints but discarded their fitted decision rule. The corrected cascade,
> A–E comparison, diffusion consistency experiment, and stochastic ablation
> have now been regenerated from all 25 manifest/checkpoint pairs. Their atomic
> outputs carry protocol hashes and clean Git provenance. PPO and Pareto results
> require explicit training authorization and remain unreported.

**Run:** 2026-08-23/24 · **Backbone:** ResNet18, real ImageNet weights via timm
**Data:** **MVTec AD** (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0)
**Categories:** 5, chosen by defect area · **Seeds:** 5, each varying the split

> **What this is.** The first results on real MVTec AD. Everything before this
> was a pipeline-correctness study on a synthetic stand-in.
>
> **Not comparable to published MVTec leaderboards.** Spec §4.2 re-splits
> `test/` into a supervised train/val/test partition and adds CutPaste
> positives, so these numbers answer a different question from unsupervised
> anomaly-detection AUROC.

```bash
py -3.14 scripts/report_phase3.py --config configs/mvtec.yaml
```

---

## 1. The headline: headroom tracks defect area

Oracle ceiling over the agent's whole action space (full image, 8 crop presets,
both resolutions), against the full-image baseline.

| category | median defect area | mean headroom |
|---|---|---|
| `screw` | 0.29 % | 36.5 ± 10.2 pp |
| `pill` | 1.03 % | 34.7 ± 9.3 pp |
| `toothbrush` | 1.08 % | **39.4 ± 12.0 pp** |
| `zipper` | 2.35 % | 23.2 ± 13.2 pp |
| `tile` | 7.93 % | 20.0 ± 12.7 pp |

Pearson −0.824, Spearman −0.70.

**Among the four well-powered categories the relationship is monotone**
(36.5 → 34.7 → 23.2 → 20.0). The one category that breaks it, `toothbrush`, has
**12 test images**. `pill` has a similar defect area with 167 images and
reports 34.7 where `toothbrush` says 39.4.

The project tests whether *where you look* matters most when the defect is small
relative to the frame. Synthetic data could not test this relationship because
its categories sat at 1.4–1.7% defect area.

### Kill check

| severity | baseline | oracle | headroom |
|---|---|---|---|
| 0 | 0.707 | 0.993 | +28.59 ± 14.41 pp |
| 2 | 0.674 | 0.955 | +28.12 ± 12.46 pp |
| 4 | 0.577 | 0.933 | **+35.61 ± 13.28 pp** |

**VERDICT: GO.** 74 of 75 cells clear 2 pp.

Headroom is large **even at severity 0, with no degradation at all**. `screw`
clean: baseline 0.552, oracle 0.991. A 0.29 % defect is roughly 7×7 pixels at
128 px, so it is invisible in the full frame whether or not anything is
degraded. On synthetic data the premise depended on artificial degradation; on
MVTec it does not. Degradation still earns its place for the restoration branch,
which has nothing to act on at severity 0.

## 2. Baselines A–E, all five degradation axes

1,875 rows: 5 categories × 5 axes × 3 severities × 5 seeds.

| method | accuracy | mean cost |
|---|---|---|
| E, tuned cascade | **0.635 ± 0.149** | **0.891** |
| A, full image | 0.633 ± 0.134 | 1.000 |
| D, confidence heuristic | 0.561 ± 0.098 | **3.698** |
| B, fixed resolution | 0.552 ± 0.094 | 0.250 |
| C, random *(floor)* | 0.510 ± 0.071 | 2.287 |

Three Phase 2 findings replicate on real data:

- **E and A are indistinguishable.** They sit 0.19 pp apart inside a ±0.14 spread. E's
  real advantage is cost (0.89 vs 1.00), not accuracy.
- **D is worse than doing nothing at 3.7× the cost.** Escalating on low
  confidence stays counterproductive when low confidence means the extra looks
  are also uninformative.
- **C establishes the floor at 0.520**, and every method clears it.

Per axis at severity 4:

| axis | A accuracy | E accuracy | E − A |
|---|---:|---:|---:|
| downsample | 0.572 | **0.604** | +0.032 |
| jpeg | **0.605** | 0.602 | −0.003 |
| blur | **0.577** | 0.577 | −0.001 |
| noise | 0.528 | **0.545** | +0.017 |
| **lowlight** | **0.515** | **0.520** | +0.005 |

Severity 0 is identical across all five axes, which is a correctness check on
the identity case and it passes. `lowlight` remains the harshest axis. The
cascade's largest severity-4 gain is on downsampling; its blur and JPEG changes
are below 0.4 pp.

## 3. Consistency signal: NOT ESTABLISHED; the ablation beats the method

2,940 observations, 5 categories × 5 seeds.

| metric | **diffusion (the claim)** | stochastic (ablation) |
|---|---|---|
| corr(agreement, error) | −0.182 | −0.240 |
| corr(prob_std, error) | +0.156 | +0.189 |
| flag precision | 0.479 | 0.587 |
| **flag recall** | **0.135** | 0.224 |
| flagging lift | +0.051 | +0.205 |
| verdict | **NOT ESTABLISHED** | **NOT ESTABLISHED** |

**Classical parameter jitter detects errors better than SD-Turbo restoration
does, on every signal metric.** That is the opposite of the premise: the whole
argument for this signal is that a *generative* prior invents structure in a way
that betrays unreliability, where mere perturbation cannot.

The corrected stochastic ablation also falls below the preregistered 0.25
recall gate. It remains stronger than diffusion, but neither
supports the headline consistency claim.

### What the continuous score recovers

| flagging rule | precision | recall | fraction flagged |
|---|---|---|---|
| binary flag | 0.479 | 0.135 | 12.2 % |
| **score threshold near 50% recall** | **0.557** | **0.510** | 39.7 % |

The continuous score is more useful than the binary threshold: it reaches
51.0% recall at 55.7% precision. That operating point flags 39.7% of samples,
so it is a review-prioritization signal rather than an error detector.

### The no-op explanation is ruled out

A powered validation divergence check used 108 images across all five
categories at severity 4. SD-Turbo caused a class flip on **38.6%** of
image/candidate comparisons, shifted probability by **0.0863** on average, and
produced pixel MAE **0.01595**. The restorer changes images
and predictions. The weak consistency result therefore cannot be dismissed as
SD-Turbo doing almost nothing under this protocol. It remains possible that a
different restoration model or strength works better; that would be a new
experiment, not a repair of this one.

## 4. Calibration: a measurement failure

Every experiment turned a probability into a class with the literal constant
`0.5`, at eight call sites. Measured ECE ran 0.27–0.46, and `tile` at severity 4
returned **AUROC 0.661 alongside accuracy 0.500 and macro-F1 0.3333 on
all five seeds with zero variance**. The predictor assigned one class to
everything. The oracle scores views by thresholded accuracy, so it reported
**0.0 pp headroom** for those five cells. They were the only five of sixty to
fail the GO threshold. The information was there; the decision rule discarded it.

Temperature and threshold are now fitted on **validation**, stored in the
checkpoint, one rule per severity.

| severity | Δaccuracy | Δmacro-F1 | ΔECE |
|---|---|---|---|
| 0 | 0.000 | +0.000 | −0.074 |
| 2 | +0.035 | +0.076 | −0.070 |
| 4 | **+0.062** | **+0.168** | **−0.167** |

Severity 0 did not move; the clean condition was sound.

| | before | after |
|---|---|---|
| GO verdict | 55 of 60 | **74 of 75** |
| severity-4 headroom | 28.08 ± **22.42** | **35.61 ± 13.28** |
| severity-4 oracle ceiling | 0.801 | 0.933 |

The variance nearly halving matters more than the mean moving: much of what
looked like seed noise was the threshold collapsing on different cells in
different seeds.

## 5. Two defects the MVTec transition exposed

### Severity was resolution-dependent

The ladders are calibrated for a 256 px source resized to 128 px, and the
parameters are absolute. Blur σ 4.6 is σ 2.3 after 256→128 but **σ 0.58** after
1024→128. Applied unscaled to MVTec, severity 4 left `screw` at **AUROC 1.000**;
the cell carrying +38.8 pp of headroom on the stand-in had become a no-op.

Degradation still happens at native resolution, because the crop premise
requires damage to live in native pixels. Each ladder now scales by its own
physics. Measured damage at 1024 px, severity 4, against the reference target:

| axis | unscaled | scaled | target |
|---|---|---|---|
| blur | 44.57 | 28.01 | 27.79 |
| downsample | 53.15 | 32.82 | 32.37 |
| noise | 37.28 | 25.36 | 25.37 |
| jpeg | 39.29 | 34.52 | 33.75 |
| lowlight | 8.80 | 8.80 | 8.86 |

**Lowlight remains unscaled**: a gain is a per-pixel multiplier and
survives the resize untouched, so it lands on target. Scaling its read
noise moved it the *wrong* way, because at gain 0.22 the extra noise clips
against zero and the asymmetry brightens the image back toward clean.

### Test splits were 73 % defective

MVTec's `test/` holds 253 positives against 93 negatives, so "always defect"
scored **0.731** without looking at a pixel. A trained model on `screw`
returned accuracy 0.7419 with macro-F1 0.4259, matching the constant predictor on
23 of 31. `train/good` holds 209–391 clean images per category and was used only
as a CutPaste source.

| | before | after |
|---|---|---|
| test balance | 253+ / 93− | 253+ / 257− |
| free accuracy | 0.731 | **0.504** |
| `screw` train | 271+ / 25− | 271+ / 217− |

Pools are disjoint across splits, so no background serves as both a paste source
and a test negative. Within train they overlap by design, so the only
difference between a positive and a negative is the pasted defect.

## 6. Threshold fitting overfits small splits

Measured, not assumed. Test-accuracy change tracked validation size
monotonically:

| category | val n | Δaccuracy |
|---|---|---|
| `screw` | 50 | +0.046 |
| `zipper` | 46 | +0.071 |
| `tile` | 34 | +0.042 |
| `toothbrush` | **12** | **−0.050** |

`toothbrush` supplied 5 of the 10 cells calibration made worse. A move is now
accepted only when it beats the 0.5 rule on validation by more than `0.5/√n`.
That took `toothbrush` to −0.017 accuracy and **+0.011** macro-F1, cut harmful
cells from 10 to 6, and extreme thresholds from 7 to 2.

The same category breaks the headroom-vs-defect-area monotonicity in §1. Two
independent lines of evidence pointing at the same weakness.

## 7. Hardware

RTX 4050 Laptop, 6141 MiB, fp16.

| tier | implementation | latency | cost (fwd passes) |
|---|---|---|---|
| 1 | CLAHE + unsharp + bilateral | 0.93 ms | 0.1405 |
| 2 | Real-ESRGAN x4 via spandrel | 86.0 ms | 13.05 |
| 3 | SD-Turbo, resident | 1.324 s | 200.81 |
| 3 | SD-Turbo, load-swapped | 4.099 s total | 621.87 |

These are 15-iteration measurements on the RTX 4050 at 128 px, normalized by a
6.59 ms ResNet18 pass. Resident and swapped prices are both retained so policy
conclusions cannot hide model residency overhead.

## 8. Counterfactual action value before training

The validation action ledger contains 29,700 rows: 2,970 initial states with
STOP, resolution, and crop alternatives measured from the same cheap starting
view. Candidate actions produced 4,878 helpful transitions and 5,291 harmful
ones. This balance supports a benefit gate; unconditional escalation would
damage more candidate decisions than it repairs.

The label-aware utility oracle reaches 0.962 accuracy from a 0.578 cheap-view
baseline at 0.129 mean incremental cost. It acts on 38.5% of samples and never
chooses a harmful action because it uses ground-truth utility. This is an
offline ceiling, not an implementable policy result. A held-out estimator must
predict utility from pre-action features before the project can claim a greedy
VOI policy.

The powered SD-Turbo subset now records each candidate outcome. Among 324
restorations, 47 repair a wrong prediction and 78 break a correct prediction;
138 remain correct and 61 remain wrong. An unconditional diffusion action has
negative decision value on this subset. The proposed restoration-benefit gate
must predict the helpful-versus-harmful difference before paying Tier 3 cost.

The descriptive diffusion risk-coverage curve lowers accepted-sample error from
0.340 at full coverage to 0.305 at 25% coverage. The relationship is weak and
non-monotonic. No review threshold has been fitted because the current artifact
has no separate calibration split.

## 9. First authorized VOI fit and corrective safety gate

The first additive utility estimator assigned the same `0.080358` advantage to
its preferred resolution action in every calibration state. It consequently
acted on every state and failed the frozen harmful-action gate at 14.08%.

The corrective MVP estimator has nonlinear utility and harm heads trained only
on development rows. Its harm cutoff was selected only on the resident
calibration split. The calibration policy acted on 54.63% of states, measured
6.61% harm, and had a 9.90% one-sided upper bound. On the frozen test population
it acted on 52.46% of states, reduced harmful action selection to **6.37%**, and
retained a **4.57 pp** gain over STOP.

This fixes the harmful-action defect but is not a research GO. The safe VOI
objective trails the paired cascade by 2.61 pp, and the category-held-out gate
fails. PPO was not launched. Since the architecture was corrected after seeing
the initial frozen-test failure, this second test pass is regression evidence;
a final confirmatory claim requires newly frozen external or untouched data.

## 10. What is not done

- **No corrected PPO or Pareto result is claimed.** Training is behind an
  explicit authorization flag. A six-setting pilot must demonstrate sustained
  validation improvement before the two best settings are evaluated across
  categories. Categories that fail the gate cannot enter the seeded sweep.
- **Every expensive stage is resumable.** Baseline cells, cascade blocks,
  consistency blocks, tuning settings, and Pareto points are persisted
  atomically with protocol hashes.
- **`toothbrush` is underpowered** at 12 test images and is reported as such
  rather than dropped.
- **The 24 pp policy-to-oracle gap** from Phase 2 is untested here.
- **No deployable VOI policy is claimed.** A fitted safety-gated estimator now
  exists, but it does not beat the paired cascade or pass every category fold.
  The separate abstention/deployment gate also remains unsupported.

## 11. Provenance

- 509 tests pass, 1 skipped. Ruff and package builds pass locally.
- The §11.4 regression guard is **armed** (4 passed, 0 skipped). It had been
  was disarmed: `_find_reference` returned the first file in directory
  order, which was a stale single-seed reference, and skipped without looking
  further. Arming it exposed a second defect. The reference is recorded on CUDA
  and re-evaluated on CPU, so one borderline sample flips and accuracy moves by
  1/n. The budget is now counted in flipped samples, not accuracy points.
  Calibration then broke it a third time: the reference records accuracy under
  the checkpoint's fitted rule while the guard still thresholded at 0.5,
  reporting `pill` seed 1 as 0.706897 against a recorded 0.655172. The guard
  now loads the checkpoint's own calibration, and a test asserts it cannot
  fall back.
- `scripts/report_phase3.py` regenerates every table here, and carries a
  stale-artefact guard that fires when `oracle_crop.csv` disagrees with
  `baseline_a.csv`. It caught that after calibration landed: 28 of 60
  cells, max drift 0.2500.
