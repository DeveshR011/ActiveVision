# ActiveVision — Results (Phase 3)

> **Reproducibility correction — 2026-08-28.** A deep audit found that the
> cascade, PPO, and consistency entry points loaded calibrated checkpoints but
> discarded their fitted decision rule, falling back to `probability >= 0.5`.
> They also used legacy non-seeded artifact paths in the standalone PPO and
> tuning commands. The code now carries calibration and split-seed provenance
> through every prediction path. Sections 2, 3, and the incomplete PPO sweep in
> section 8 are retained as historical measurements but **must be regenerated
> before they are quoted as current results**. The Baseline A, oracle-headroom,
> degradation-scaling, split-balance, and calibration findings are unaffected.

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
**12 test images**. `pill` sits at effectively the same defect area with 167 and
reports 34.7 where `toothbrush` says 39.4.

This is the premise the project rests on — that *where you look* matters most
when the defect is small relative to the frame — and it could not be tested on
synthetic data, where every category sat at 1.4–1.7 % defect area. It is the
first measurement to give §6.1 real work to do.

### Kill check

| severity | baseline | oracle | headroom |
|---|---|---|---|
| 0 | 0.707 | 0.993 | +28.59 ± 14.41 pp |
| 2 | 0.674 | 0.955 | +28.12 ± 12.46 pp |
| 4 | 0.577 | 0.933 | **+35.61 ± 13.28 pp** |

**VERDICT: GO** — 74 of 75 cells clear 2 pp.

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
| E — tuned cascade | 0.627 ± 0.148 | 0.802 |
| A — full image | 0.624 ± 0.136 | 1.000 |
| D — confidence heuristic | 0.556 ± 0.091 | **3.698** |
| B — fixed resolution | 0.550 ± 0.092 | 0.250 |
| C — random *(floor)* | 0.520 ± 0.067 | 2.287 |

Three Phase 2 findings replicate on real data:

- **E and A are indistinguishable** — 0.2 pp apart inside a ±0.14 spread. E's
  real advantage is cost (0.80 vs 1.00), not accuracy.
- **D is worse than doing nothing at 3.7× the cost.** Escalating on low
  confidence stays counterproductive when low confidence means the extra looks
  are also uninformative.
- **C establishes the floor at 0.520**, and every method clears it.

Per axis at severity 4:

| axis | accuracy | E − A |
|---|---|---|
| downsample | 0.599 | +0.020 |
| jpeg | 0.573 | +0.008 |
| noise | 0.545 | +0.016 |
| blur | 0.530 | +0.015 |
| **lowlight** | **0.511** | −0.002 |

Severity 0 is identical across all five axes (0.6969), which is a correctness
check on the identity case and it passes. `lowlight` is the harshest axis and
the only one where the cascade does not help — coherent with it being the one
axis that is genuinely resolution-invariant (§5): its damage is a global
intensity change, and there is no spatial detail for a closer or cheaper look
to exploit.

## 3. Consistency signal — NOT ESTABLISHED, and the ablation beats the method

2,940 observations, 5 categories × 5 seeds.

| metric | **diffusion (the claim)** | stochastic (ablation) |
|---|---|---|
| corr(agreement, error) | −0.128 | −0.225 |
| corr(prob_std, error) | +0.133 | +0.182 |
| flag precision | 0.513 | 0.582 |
| **flag recall** | **0.092** | 0.276 |
| flagging lift | +0.068 | +0.222 |
| verdict | **NOT ESTABLISHED** | supported |

**Classical parameter jitter detects errors better than SD-Turbo restoration
does, on every signal metric.** That is the opposite of the premise: the whole
argument for this signal is that a *generative* prior invents structure in a way
that betrays unreliability, where mere perturbation cannot.

Recall 0.092 is worse than Phase 2's already-failing 0.207, on a 2.2× larger
sample.

### What the continuous score recovers

| flagging rule | precision | recall | fraction flagged |
|---|---|---|---|
| binary flag | 0.513 | 0.092 | 8.0 % |
| **score threshold** | **0.513** | **0.507** | 43.7 % |

At identical precision the continuous score reaches **recall 0.507 against the
flag's 0.092** — 5.5×, purely from moving the operating point. The binary flag
was a badly chosen threshold, not a measurement of the signal's ceiling.

But precision 0.513 against a 0.450 base error rate is a lift of +0.06. The
signal is real and weak. It is usable as a precision-oriented review queue at
~50 % recall; it is not an error detector.

### The open question

Two explanations are not yet distinguished:

1. **The premise is wrong** — a genuine finding.
2. **SD-Turbo at 4 steps / strength 0.35 barely changes the image**, so its
   candidates are near-identical and disagreement cannot arise — a parameter
   problem wearing a negative result's clothes.

`zipper` severity 4 flagged **0.000** — not one image — which fits (2) better
than (1). Measuring how far the restored candidates actually diverge is minutes
of compute and settles it. **Do this before writing the signal up either way.**

## 4. Calibration — a measurement failure, not a cosmetic one

Every experiment turned a probability into a class with the literal constant
`0.5`, at eight call sites. Measured ECE ran 0.27–0.46, and `tile` at severity 4
returned **AUROC 0.661 alongside accuracy exactly 0.500 and macro-F1 0.3333 on
all five seeds with zero variance** — a predictor assigning one class to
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

Severity 0 moves by exactly zero — nothing was broken there.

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
1024→128. Applied unscaled to MVTec, severity 4 left `screw` at **AUROC 1.000** —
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

**Lowlight is deliberately unscaled**: a gain is a per-pixel multiplier and
survives the resize untouched, so it already lands on target. Scaling its read
noise moved it the *wrong* way, because at gain 0.22 the extra noise clips
against zero and the asymmetry brightens the image back toward clean.

### Test splits were 73 % defective

MVTec's `test/` holds 253 positives against 93 negatives, so "always defect"
scored **0.731** without looking at a pixel — and a trained model on `screw`
returned accuracy 0.7419 with macro-F1 0.4259, exactly the constant predictor on
23 of 31. `train/good` holds 209–391 clean images per category and was used only
as a CutPaste source.

| | before | after |
|---|---|---|
| test balance | 253+ / 93− | 253+ / 257− |
| free accuracy | 0.731 | **0.504** |
| `screw` train | 271+ / 25− | 271+ / 217− |

Pools are disjoint across splits, so no background serves as both a paste source
and a test negative. Within train they deliberately overlap, so the only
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
| 1 | CLAHE + unsharp + bilateral | 1.1 ms | 0.30 |
| 2 | Real-ESRGAN x4 via spandrel | 109 ms | 28.97 |
| 3 | SD-Turbo, resident | 1226 ms | ~326 |
| 3 | SD-Turbo, load-swapped | 60.9 s | 16,180 |

The load swap is 98 % of Tier 3's cost. Batched inference gives 8.19×
throughput at batch 16; 8 parallel environments cost 22.4 MiB, flat.

## 8. What is not done

- **The Pareto F-vs-G sweep is incomplete.** 3 of 9 points at seed 0. The three
  finished points are inspection-only (F), and show the cost term doing real
  work: `cw=0.0` burns 7.83 steps for accuracy 0.478, `cw=0.2` reaches 0.652 at
  0.42 steps. The six restoration points are materially slower. Seeds on this
  sweep remain the largest outstanding gap, exactly as in Phase 2.
- **The sweep's cost was underestimated by ~2.5×.** The estimate came from Phase
  2's 6.6 h on synthetic 256 px images; real MVTec at 1024 px costs more per
  step throughout. Dropping `cw=0.0` — least informative and most expensive,
  since burning steps means maximum restoration calls — roughly halves the
  remaining work.
- **The consistency divergence check** (§3) has not been run.
- **`toothbrush` is underpowered** at 12 test images and is reported as such
  rather than dropped.
- **The 24 pp policy-to-oracle gap** from Phase 2 is untested here.

## 9. Provenance

- 482 tests pass, 1 skipped.
- The §11.4 regression guard is **armed** (4 passed, 0 skipped). It had been
  silently disarmed: `_find_reference` returned the first file in directory
  order, which was a stale single-seed reference, and skipped without looking
  further. Arming it exposed a second defect — the reference is recorded on CUDA
  and re-evaluated on CPU, so one borderline sample flips and accuracy moves by
  1/n. The budget is now counted in flipped samples, not accuracy points.
  Calibration then broke it a third time: the reference records accuracy under
  the checkpoint's fitted rule while the guard still thresholded at 0.5,
  reporting `pill` seed 1 as 0.706897 against a recorded 0.655172. The guard
  now loads the checkpoint's own calibration, and a test asserts it cannot
  silently fall back.
- `scripts/report_phase3.py` regenerates every table here, and carries a
  stale-artefact guard that fires when `oracle_crop.csv` disagrees with
  `baseline_a.csv` — it caught exactly that after calibration landed, 28 of 60
  cells, max drift 0.2500.
