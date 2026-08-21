# ActiveVision — Results (Phase 2)

**Run:** 2026-08-22 · **Backbone:** ResNet18, **real ImageNet weights** via timm
**Data:** synthetic MVTec-layout stand-in, difficulty-calibrated to 0.525. **Not MVTec AD.**
**Seeds:** 5 (each varying the split, not only initialisation)

> **What this is.** A synthetic-data study with real pretrained weights, real
> restoration models (Real-ESRGAN and SD-Turbo), and error bars. It establishes
> that the pipeline is correct and the experiments are correctly specified.
> **It is not the thesis result** — that needs MVTec AD, which is licence-gated.
>
> The previous version of this file is superseded. Six of its claims were
> overturned by more measurement; see §7.

```bash
py -3.14 scripts/run_all.py --config configs/phase2.yaml --force
```

---

## 1. Baseline A — full-image inference

3 categories × 5 seeds × 3 severities, 45 rows. Every row `weights_source=pretrained`.

| severity | accuracy | AUROC |
|---|---|---|
| 0 | 0.948 ± 0.021 | 0.982 |
| 2 | 0.905 ± 0.034 | 0.955 |
| 4 | **0.500 ± 0.004** | 0.513 |

At severity 4 the full-image view is at chance. That does **not** mean the
information is gone — see §3.

## 2. Baselines A–E across every degradation axis

1,125 rows: 3 categories × 5 axes × 3 severities × 5 seeds.

| method | accuracy | mean cost |
|---|---|---|
| E — tuned cascade | 0.810 ± 0.169 | 0.992 |
| A — full image | 0.791 ± 0.189 | 1.000 |
| B — fixed resolution | 0.637 ± 0.102 | 0.250 |
| D — confidence heuristic | 0.632 ± 0.125 | 3.674 |
| C — random *(sanity floor)* | 0.490 ± 0.039 | 2.565 |

**E's 1.9 pp lead over A sits inside a ±0.17 spread — the two are
indistinguishable.** Earlier single-seed runs showed E winning clearly, and that
claim does not survive error bars. This is the clearest case in the project of
seeds changing a conclusion.

Two results that do hold:

- **D, the naive confidence heuristic, is worse than doing nothing** (0.632 vs
  0.791) at **3.7× the cost**. Escalating on low confidence is counterproductive
  when low confidence means the extra looks are also uninformative.
- **C establishes the floor at 0.490.** Every method clears it.

## 3. Oracle kill check — severity 4 is the richest cell

Ceiling over the agent's whole action space (full image, 8 crop presets, both
resolutions).

| severity | baseline | oracle | headroom |
|---|---|---|---|
| 0 | 0.948 | 1.000 | +5.23 ± 2.10 pp |
| 2 | 0.905 | 1.000 | +9.47 ± 3.40 pp |
| **4** | **0.500** | **0.888** | **+38.79 ± 14.88 pp** |

**VERDICT: GO** — 45 of 45 cells clear the 2 pp threshold.

Severity 4 has AUROC 0.513 on the full image yet **+38.8 pp of headroom**. The
defect survives in views the default one does not show: a tight crop preserves
relative detail, and a lower resolution acts as a matched filter against blur.
"No information in one view" is not "no information in the frame" — which is
the premise the whole project rests on.

## 4. F vs G — restoration helps, once the agent is actually trained

`weave`, severity 4. Baseline A 0.500, cascade 0.546, oracle 0.888.

| method | pricing | cw=0.0 | cw=0.05 | cw=0.2 |
|---|---|---|---|---|
| F — inspection only | — | 0.500 | 0.500 | 0.511 |
| **G — + restoration** | resident | 0.500 | **0.648** | 0.489 |
| G | swapped | 0.511 | 0.625 | 0.580 |
| G | counterfactual | 0.500 | 0.500 | 0.602 |

Best G is **0.648 at cost 0.57** — +14.8 pp over Baseline A, +10 pp over the
cascade, at roughly half the compute. G beats F by ~14 pp.

The learned policy concentrates on **tight crops** (zoom 0.25 at 0.184 and
0.183, against a uniform 0.071), i.e. it learned to zoom in, which is what
survives heavy blur.

The cost term does real work: at `cw=0.0` the agent burns all 8 steps for
nothing (cost 4.61 resident, 25.52 swapped, both ~0.50 accuracy). Pricing
compute is what produces the efficient operating point, not just efficiency.

### The caveat that stops this being quotable

**Free Tier 3 (counterfactual, 0.602) scores below costly Tier 3 (resident,
0.648).** That cannot be true in principle — cheapening an action cannot make
the optimal policy worse. It is direct evidence that run-to-run variance at this
horizon is comparable to some of the gaps being read.

So the 14 pp G-vs-F gap is **directionally credible but not established**. The
sweep is single-seed; it was skipped for seeds because it costs ~20× any other
stage. **Seeds on the sweep are the first thing to fix.**

## 5. Consistency signal (§3, §7.4) — NOT ESTABLISHED, but characterised

Real SD-Turbo, 1,350 observations across 5 seeds.

| metric | value | claim | |
|---|---|---|---|
| corr(agreement, error) | −0.288 | negative | ✅ |
| corr(prob_std, error) | +0.189 | positive | ✅ |
| flagged | 168 of 1350 (12.4%) | | |
| flag precision | 0.696 | | |
| **flag recall** | **0.207** | | ❌ |
| error rate, flagged | 0.696 | | |
| error rate, unflagged | 0.378 | | |
| lift | +0.318 | positive | ✅ |

Both correlations now carry the predicted sign, on a flagged sample 24× larger
than the earlier single-seed run (which had 7 flags and the *wrong* sign on
`prob_std`). Flagged cases are **1.8× more likely to be wrong**, so the signal
is real.

It still fails the bar: **recall 0.207** means 79% of errors are never flagged.
Useful as a precision-oriented review queue; not usable as an error detector.
Lowering the threshold or replacing the binary flag with a continuous score is
the obvious next step.

## 6. Hardware (§4, §7.6)

RTX 4050 Laptop, 6141 MiB, fp16. All tiers measured on real weights.

| tier | implementation | latency | cost (fwd passes) |
|---|---|---|---|
| 1 | CLAHE + unsharp + bilateral | 1.1 ms | **0.30** |
| 1 | *with NLM denoise (rejected)* | 89 ms | 29.8 |
| 2 | Real-ESRGAN x4 via spandrel | 109 ms | **28.97** |
| 3 | SD-Turbo, resident | 1226 ms | ~326 |
| 3 | SD-Turbo, load-swapped | 60.9 s | **16,180** |

**The load swap is 98% of Tier 3's cost** (59.5 s of 60.9 s). On 6 GB it is so
dominant that Tier 3 is unusable per-image unless the model stays resident.

Two placeholder costs were wrong before measurement: Tier 2 by **6.4×**, and
Tier 1 by **99×** in the other direction (NLM denoise). A wrong price does not
crash — it silently teaches the agent the wrong economics.

**Batched inference** (§10.1): 8.19× throughput at batch 16; 8 parallel
environments cost **22.4 MiB**, flat, because one model serves all of them.

## 7. Claims this phase overturned

Every one traces to the same three causes: single seeds, a from-scratch
backbone, and 4–10 gradient updates.

| earlier claim | what measurement showed |
|---|---|
| "cascade beats RL 4.5×" | environment artifact — `reset()` billed a full-resolution observation before the agent could act |
| "no method beats a tuned cascade" | E and A are indistinguishable within ±0.17 |
| "severity 4 is a dead cell" | richest cell, +38.8 pp headroom |
| "hyperparameters don't matter" | nothing was learning in any of the 18 configs |
| "RL captures none of the headroom" | captures +14.8 pp once trained |
| "restoration is ignored once priced" | helps by ~14 pp |

### The root cause worth remembering

`updates = total_timesteps / (n_steps × n_envs)`. Every RL run used 256 × 8 =
2048 per rollout, so 10k timesteps bought **4 gradient updates** and 20k bought
9. The action mix was uniform — an untrained policy — which was being read as
deliberate behaviour.

The fix was **shrinking the rollout, not raising timesteps**: 32 × 4 = 128 gives
234 updates at 30k timesteps. Raising timesteps instead would have cost ~6 h per
G point, because Tier 3 calls scale with timesteps, not updates.

## 8. Known limitations

- **Synthetic data.** Nothing transfers to MVTec AD without re-running.
- **The F-vs-G sweep is single-seed**, and its internal inconsistency (free
  Tier 3 scoring below costly Tier 3) shows the noise floor is comparable to
  some reported gaps. Fix this first.
- The consistency signal misses 79% of errors.
- The difficulty calibration used ~3× less training data than the real run and
  under-predicted final accuracy (0.854 predicted, 0.948 measured).
- 234 updates produced learning but left 24 pp between the best policy (0.648)
  and the oracle (0.888). Whether that closes with more updates is untested.
