# ActiveVision — Results

> # SUPERSEDED
>
> Every number below comes from **SmallCNN trained from scratch**
> (`weights_source=random`) on the **difficulty-1.0** synthetic dataset, at a
> **single seed**, with **stand-in restorers** in baseline G.
>
> Phase 2 has since changed all four of those inputs: backbones load real
> ImageNet weights through timm, the dataset is calibrated to difficulty 0.525,
> experiments run across five seeds, and baseline G uses real Real-ESRGAN and
> SD-Turbo. **Do not quote anything here.** It is retained to show what the
> pipeline produced before those corrections, and because two of its findings
> were themselves corrections worth keeping visible.

**Run:** 2026-08-20 · **Data:** synthetic MVTec-layout stand-in, 3 categories, 2880 images. **Not MVTec AD.**
**Backbone:** SmallCNN trained from scratch — `weights_source=random` on every row.

> **Read this first.** MVTec AD is licence-gated and `download.pytorch.org` is
> unreachable, so every number below comes from a from-scratch model on
> synthetic data. They establish that the pipeline is correct and the
> experiments are correctly specified. **They are not the thesis result.**
> Re-run against MVTec AD with pretrained weights before writing anything up.
>
> Tier 2 (Real-ESRGAN) and Tier 3 (SD-Turbo) **did** execute — those are real
> measurements on real weights.

```bash
py -3.14 scripts/run_all.py --config configs/train_full_smallcnn.yaml --force
```

---

## 1. Headline: no method beats a tuned cascade, and RL only ties

`weave`, blur severity 4 — the one cell with real headroom (Baseline A = 0.534,
oracle ceiling = 1.000, so +46.6 pp available):

| method | accuracy | mean cost | note |
|---|---|---|---|
| A — full image | 0.534 | 1.00 | |
| B — fixed resolution | 0.989 | **0.250** | a one-line rule |
| E — tuned cascade | 0.989 | **0.250** | |
| **F — RL, tuned** | **0.989** | **0.250** | 0 steps |
| **G — RL + restoration** | **0.989** | **0.250** | 0 steps |
| oracle ceiling | 1.000 | 13.8 | |

Every method converges to the same point, and RL reaches it with **zero
actions** — it learns to stop immediately at the cheap starting resolution.

**On this data the task rewards picking the right fixed resolution, not
adaptivity.** RL does not lose; it rediscovers a rule you could write by hand.
Spec §5 anticipates exactly this and calls it publishable. Whether it survives
contact with MVTec AD — where defect scale varies *within* a category — is the
open question, and the single most important thing to run next.

### Two earlier claims this corrects

An earlier version of this file reported *"the cascade beats RL 4.5×"*. That was
an artefact of the environment, not a property of RL: `reset()` billed a
full-resolution observation before the agent could act, so it paid 1.0 before
making a decision while the cascade started at 0.25. With the environment
starting cheap, the gap disappears entirely.

It also reported *"restoration hurt"*. The completed sweep shows G ≤ F at every
budget with **equality** once restoration is priced honestly — the agent learns
to never invoke it. Cheap restoration is harmful; correctly-priced restoration
is ignored.

## 2. Full severity ladder — the crossover (spec §7.5)

450 cells: 3 categories × 5 degradation axes × 6 severities. Earlier sweeps ran
only `blur` at severities 0 and 4, which hid this entirely.

| method | sev 0 | 1 | 2 | 3 | 4 | 5 | mean acc | mean cost |
|---|---|---|---|---|---|---|---|---|
| A — full image | **0.992** | 0.914 | 0.839 | 0.749 | 0.680 | 0.656 | 0.805 | 1.000 |
| B — fixed resolution | 0.818 | 0.810 | 0.779 | 0.753 | 0.771 | 0.742 | 0.779 | 0.250 |
| C — random *(floor)* | 0.614 | 0.590 | 0.565 | 0.567 | 0.567 | 0.558 | 0.577 | 2.565 |
| D — confidence heuristic | 0.814 | 0.783 | 0.735 | 0.723 | 0.717 | 0.665 | 0.740 | 1.741 |
| **E — tuned cascade** | 0.981 | **0.942** | **0.862** | **0.817** | **0.810** | **0.748** | **0.860** | 0.362 |

Three things fall out:

1. **Full-image inference collapses 34 pp** across the ladder (0.992 → 0.656)
   while a fixed low resolution is nearly flat, losing only 8 pp. **B overtakes
   A at around severity 3.** Downsampling a degraded image acts as a matched
   filter, discarding frequencies that now carry only artefacts.
2. **The cascade tracks the better of the two everywhere**, at 0.36× the compute
   of full-image inference. This is what adaptivity is actually worth here.
3. **D, the naive confidence heuristic, is worse than doing nothing** (0.740 vs
   0.805) while costing 1.7×. Low confidence under heavy degradation means the
   extra looks are *also* uninformative, so escalating on it is counterproductive.
   A useful negative result: adaptivity is not free, it has to be tuned.

**The sanity floor exists now**: C (random) = 0.577. Every method clears it, so
no result above is chance. That question previously had no answer.

## 3. Consistency signal (spec §3, §7.4) — NOT ESTABLISHED

Run against **real SD-Turbo**, 270 images, 3 seeds each.

| metric | value | claim | |
|---|---|---|---|
| corr(agreement, error) | **−0.602** | negative | ✅ |
| corr(prob_std, error) | **−0.096** | positive | ❌ |
| flag precision | 0.857 | | |
| flag recall | **0.146** | | |
| flagged | **7 of 270** | | |
| flagging lift | +0.724 | positive | ⚠️ |

The lift looks excellent and the verdict is still **NOT ESTABLISHED**, because:

- **Only 7 images were ever flagged.** The +0.724 lift is 6 errors out of 7
  flags. That is not a measurement, it is an anecdote.
- **Recall is 0.146** — 41 errors occurred, the signal caught 6.
- **The spread variant has the wrong sign.** `prob_std` was supposed to rise
  with error; it falls.
- **It is blind exactly where it is needed.** At `weave` severity 4 there were
  **15 errors and 0 flags**.

An earlier run using a stochastic-classical stand-in reported corr −0.72 and a
clean SUPPORTED. **Real diffusion is substantially weaker**, which vindicates
having labelled the stand-in a stand-in: parameter jitter cannot invent
structure, and inventing structure is the failure the signal exists to catch.

The directional effect on agreement is real. The signal as specified fires far
too rarely to act on. Making it useful needs a lower flagging threshold or a
continuous score rather than a binary flag — worth trying, not yet earned.

## 4. Hardware (spec §4, §7.6)

RTX 4050 Laptop, 6141 MiB, fp16.

**Restoration tiers, all measured on real weights:**

| tier | implementation | latency | cost (fwd passes) |
|---|---|---|---|
| 1 — classical | CLAHE + unsharp + bilateral | 1.1 ms | **0.30** |
| 1 — with NLM denoise | *(rejected)* | 89 ms | 29.8 |
| 2 — super-resolution | Real-ESRGAN x4 via spandrel | 109 ms | **28.97** |
| 3 — generative, resident | SD-Turbo, 4 steps, 3 seeds | 1226 ms | ~326 |
| 3 — generative, load-swapped | SD-Turbo, loaded per call | 60.9 s | **16,180** |

**The load swap is 98% of Tier 3's cost** — 59.5 s of 60.9 s. Spec §4 asks for
swap latency to be reported rather than treated as rounding; on 6 GB it is so
dominant that Tier 3 is unusable as a per-image action unless the model stays
resident, and keeping 2.5 GB resident competes with everything else.

Two placeholder costs were wrong by large factors before measurement: Tier 2 by
**6.4×** (4.0 → 28.97) and Tier 1 by **99×** in the other direction, because the
default included non-local-means denoising at 29.8 passes. A wrong price does
not crash — it silently teaches the agent the wrong economics.

**Backbones**, fp16, 224 px:

| backbone | params | ms/img @1 | ms/img @8 | VRAM |
|---|---|---|---|---|
| SmallCNN | 1.17M | — | ~2.9 | 8 MiB |
| MobileNetV3-Small | 0.93M | 6.13 | 0.68 | 8 MiB |
| ResNet18 | 11.18M | **2.52** | **0.44** | 47 MiB |
| ViT-S/16 | 21.67M | 7.04 | 0.82 | 88 MiB |
| ViT-B/16 | 85.80M | 8.70 | 3.88 | 341 MiB |

**Batched inference** (spec §10.1): 8.19× throughput at batch 16, and 8 parallel
environments cost **22.4 MiB** — flat, because one model serves all of them. The
naive `SubprocVecEnv` route would have been 8 model copies plus 8 CUDA contexts;
it is refused in code rather than warned about.

Peak VRAM for the whole PPO loop was **~101 MiB**. The 6 GB budget was never
close to binding — wall-clock is the limiting resource, exactly as §4 argues.

## 5. Baseline A and the kill check

| category | sev 0 | sev 2 | sev 4 |
|---|---|---|---|
| bracket | 0.989 | 0.989 | 0.932 |
| panel | 0.989 | 0.977 | 0.909 |
| weave | 1.000 | 0.921 | **0.534** |

Oracle headroom over the agent's **whole** action space (full image, 8 crop
presets, both resolutions):

| category | sev 0 | sev 2 | sev 4 |
|---|---|---|---|
| bracket | +0.00 | +0.00 | +5.68 |
| panel | +1.14 | +2.27 | +6.82 |
| weave | +0.00 | +7.95 | **+46.59** |

**VERDICT: GO** — 5 of 9 cells clear the 2 pp threshold.

## 6. PPO tuning changes nothing

18 configurations over learning rate, entropy coefficient and rollout length,
selected on validation with the same objective the cascade is tuned against.

**Score spread: exactly 0.000.** Every configuration reaches 0.9773 @ cost
0.250. This closes the fairness objection — RL is now tuned as carefully as the
cascade's thresholds — while showing that tuning was never what held RL back.
Once the environment starts cheap, the task has a single dominant strategy that
every setting finds.

---

## Findings that contradict the spec

1. **§4 — "ViT-S runs far slower than MobileNetV3-Small."** Measured 1.15× at
   batch 1, and ResNet18 is 2.4× *faster* than MobileNetV3-Small. Depthwise
   convolutions are kernel-launch-bound on a modern GPU; parameter count does
   not predict latency.
2. **§3 — "Tier 1 classical is ~free."** True at 0.30 passes for
   CLAHE/unsharp/bilateral, false at 29.8 for non-local-means. Including NLM by
   default made the cheap rung cost more than Tier 2 and inverted the ladder.
3. **§8 — MVTec AD as the dataset.** Its images are clean, so the restoration
   tiers have no degradation to act on. The calibrated degradation protocol
   exists to resolve this and is what made §7.5 measurable at all.
4. **§5 — RL as the proposed system.** On this data a tuned cascade is never
   beaten, and RL ties only by rediscovering a fixed rule.
5. **§3 — the consistency signal.** Directionally real, but fires on 2.6% of
   images and misses 85% of errors.

## Known limitations

- Synthetic data, from-scratch weights. **Nothing here transfers to MVTec AD
  without re-running.**
- Single seed throughout — no error bars on any number.
- Tier costs calibrated for SmallCNN at 128 px; they shift with the backbone.
- The consistency result rests on 7 flagged images.
- `weave` alone was hyperparameter-tuned; the null result makes this moot.
