# ActiveVision — Results

**Run date:** 2026-08-19
**Data:** synthetic MVTec-layout stand-in (3 categories, 2880 images). **Not MVTec AD.**
**Backbone:** SmallCNN, trained from scratch. `weights_source=random` on every row.

> **Read this first.** Neither `download.pytorch.org` nor `huggingface.co` is
> reachable from this machine, so no pretrained weights and no SD-Turbo. Every
> number below is from a from-scratch model on synthetic data. They validate
> that the pipeline works and that the experiments are correctly specified.
> They are **not** the thesis result. Re-run against MVTec AD with pretrained
> weights before writing anything up.

Reproduce with:

```bash
py -3.14 scripts/run_all.py --config configs/train_full_smallcnn.yaml --force
```

---

## Baseline A — full-image inference (spec §5.A)

| category | sev 0 | sev 2 | sev 4 |
|---|---|---|---|
| bracket | 0.989 | 0.989 | 0.932 |
| panel | 0.989 | 0.977 | 0.909 |
| weave | 1.000 | 0.921 | **0.534** |

`weave` at severity 4 is the one genuinely hard cell, and it carries the rest
of the analysis.

## Oracle-crop kill check (spec §6.4)

Ceiling of the agent's **whole** action space — full image, 8 crop presets, and
both resolution levels.

| category | sev 0 | sev 2 | sev 4 |
|---|---|---|---|
| bracket | +0.00 | +0.00 | +5.68 |
| panel | +1.14 | +2.27 | +6.82 |
| weave | +0.00 | +7.95 | **+46.59** |

**VERDICT: GO** — 5 of 9 cells clear the 2.0 pp threshold, best +46.59 pp.

## Baseline E — tuned early-exit cascade (spec §5.E)

Thresholds fitted on validation, scored on test.

| category | sev 0 | sev 2 | sev 4 |
|---|---|---|---|
| bracket | 0.955 @ 0.26 | 0.977 @ 0.25 | 0.966 @ 0.25 |
| panel | 0.989 @ 0.64 | 0.977 @ 0.69 | 0.966 @ 0.25 |
| weave | 1.000 @ 0.58 | 1.000 @ 0.54 | 0.989 @ 0.25 |

Accuracy @ mean cost in base-forward-pass units. The cascade matches
full-image accuracy at **0.25–0.69×** the compute.

## Consistency signal (spec §3, §7.4) — SUPPORTED

| metric | value | claim | |
|---|---|---|---|
| corr(agreement, error) | **−0.724** | negative | ✅ |
| corr(prob_std, error) | **+0.817** | positive | ✅ |
| error rate, flagged | 0.794 | | |
| error rate, unflagged | 0.439 | | |
| **flagging lift** | **+0.355** | positive | ✅ |

Flagged cases are ~1.8× more likely to be wrong, so routing them to a human
review queue is worth the cost. **Caveat:** run with the stochastic-classical
stand-in, not Tier 3 diffusion. A generative prior can invent structure that
parameter jitter cannot, which is the specific failure the signal exists to
catch — so this supports the *method*, not yet the diffusion result.

## Headline comparison — weave, severity 4

Baseline A here is 0.534, so this is the cell where adaptivity can pay.

| method | accuracy | mean cost | note |
|---|---|---|---|
| A — full image | 0.534 | 1.00 | |
| **E — tuned cascade** | **0.989** | **0.25** | **best accuracy AND cheapest** |
| F — RL, inspection only | 0.989 | 1.13 | 4.5× the cascade's cost |
| G — RL + restoration | 0.989 | 1.13 | identical to F; restoration priced out |
| oracle ceiling | 1.000 | 13.8 | |

Both RL rows are the best point on each curve. The full sweep is below.

### The cascade beats RL

Equal accuracy at **4.5× less compute**. This is exactly the outcome spec §5
anticipates: *"If RL can't beat a well-tuned cascade, that's the actual
finding, and it's still publishable."*

The mechanism is clear and is a **design flaw in the environment, not a fact
about RL**. The winning move in this regime is "use a lower resolution", and:

- the cascade *starts* at its cheapest stage and exits there, paying 0.25;
- the RL env charges a **full-resolution observation at `reset()`** before the
  agent may choose anything, so the agent pays 1.0 before it can act, then
  0.13 more to fix it.

The agent cannot beat 1.0 in an environment that bills it 1.0 up front. Making
the initial observation resolution an action (or starting at the cheapest
level) is the obvious next experiment, and it is the single highest-value
change to try.

### Restoration adds nothing (F vs G, spec §7.3)

The full sweep, weave at severity 4:

| cost_weight | F accuracy | F cost | G accuracy | G cost |
|---|---|---|---|---|
| 0.00 | 0.523 | 1.50 | 0.534 | 9.00 |
| 0.01 | 0.989 | 1.48 | 0.807 | 1.56 |
| 0.03 | 0.989 | 1.13 | 0.864 | 1.63 |
| 0.08 | 0.989 | 1.13 | **0.989** | **1.13** |
| 0.20 | 0.989 | 1.13 | **0.989** | **1.13** |

**G ≤ F at every budget, with equality only once restoration is priced out.**
At `cost_weight` 0.08 and above G matches F exactly — the agent has learned to
never invoke a restoration action, so G degenerates into F. Cheap restoration
is actively harmful (0.807 and 0.864 at low prices); expensive restoration is
merely ignored.

Two things follow, and they point in opposite directions:

- **Negative for restoration.** On this data gated restoration buys nothing
  over inspection alone, at any compute budget. That is the §7.3 answer.
- **Positive for the gating mechanism.** The agent correctly learned to
  suppress an action that hurts it, once that action carried an honest price.
  The gate works even though what it gates does not.

Why restoration fails here:

1. The stand-in restorer is a *sharpener*, not a *deblurrer*. Against Gaussian
   blur it amplifies noise without recovering structure.
2. Unbounded restoration degrades the image away from the training
   distribution — with compute free, G spends all 8 steps restoring and lands
   at 0.534. The cost term is therefore protecting **accuracy**, not just
   efficiency, which is a stronger argument for cost-aware control than the
   spec itself makes.

A real deblurring model (NAFNet at Tier 2, or a distilled diffusion restorer at
Tier 3) could plausibly reverse this. Until that is measured, restoration is
**not** shown to help.

## Emergent quality-regime behaviour (spec §7.5)

The optimal input resolution **inverts** with degradation:

| | 32px | 64px | 96px | 128px |
|---|---|---|---|---|
| severity 0 | 0.580 | 0.989 | 0.989 | **1.000** |
| severity 4 | 0.977 | **0.989** | 0.943 | 0.534 |

Downsampling a heavily blurred image acts as a matched filter: it discards
frequencies that now carry only blur artefacts. The trained policy found this
without reward shaping — full resolution when clean, 64px when blurred. §7.5
asks whether the policy differs by image-quality regime; the answer is **yes,
emergently**.

## Hardware (spec §7.6)

Measured on the RTX 4050 Laptop (6141 MiB), fp16.

| backbone | params | ms/img @1 | ms/img @8 | VRAM |
|---|---|---|---|---|
| SmallCNN | 1.17M | — | ~2.9 | 8 MiB |
| MobileNetV3-Small | 0.93M | 6.13 | 0.68 | 8 MiB |
| ResNet18 | 11.18M | **2.52** | **0.44** | 47 MiB |
| ViT-S/16 | 21.67M | 7.04 | 0.82 | 88 MiB |
| ViT-B/16 | 85.80M | 8.70 | 3.88 | 341 MiB |

Peak VRAM for the whole PPO loop was **~101 MiB** — the 6 GB budget was never
close to binding. Wall-clock, not memory, is the limiting resource, exactly as
§4 argues.

**Restoration tier costs**, in base-forward-pass units:

| tier | measured |
|---|---|
| Tier 1, CLAHE+unsharp+bilateral | **0.31** |
| Tier 1 with NLM denoise | **29.4** |

---

## Findings that contradict the spec

1. **§4: "ViT-S runs far slower than MobileNetV3-Small."** Measured 1.15× at
   batch 1, and ResNet18 is 2.4× *faster* than MobileNetV3-Small. Depthwise
   convolutions are kernel-launch-bound on a modern GPU, so parameter count
   does not predict latency.
2. **§3: "Tier 1 classical is ~free."** True for CLAHE/unsharp/bilateral
   (0.31 passes), false for non-local-means denoising (29.4 passes). Including
   NLM by default made the cheap rung cost more than Tier 2 and inverted the
   escalation ladder.
3. **§8: MVTec AD as the dataset.** Its images are clean, so the restoration
   tiers have no degradation to act on. The calibrated degradation protocol
   (§4.3 of the design doc) exists to resolve this and is what made the §7.5
   result measurable at all.
4. **§5: RL as the proposed system.** On this data the tuned cascade wins
   outright. Report it.

## Known limitations

- Synthetic data, from-scratch weights. Nothing here transfers to MVTec AD
  without re-running.
- Tier 2 (spandrel) and Tier 3 (SD-Turbo) never ran — no network. Both code
  paths fail loudly rather than silently degrading.
- The consistency result uses the stochastic stand-in, not diffusion.
- The RL env's mandatory full-resolution first observation structurally
  handicaps the agent against the cascade. Fix before concluding anything about
  RL's ceiling.
- Tier costs for Tier 2/3 remain uncalibrated placeholders.
