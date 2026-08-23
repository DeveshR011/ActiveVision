# Calibration and trust — Phase 3 refinement design

**Date:** 2026-08-23
**Status:** approved, in implementation
**Supersedes nothing.** Extends the Phase 3 MVTec run (`configs/mvtec.yaml`).

## Problem

The Phase 3 baseline+oracle run on real MVTec AD produced a headline result —
oracle headroom is monotonically inverse to defect area, +40.1 pp at 0.29%
falling to +9.6 pp at 7.93% — but three defects make parts of it untrustworthy.

### 1. A hard 0.5 threshold on a badly calibrated model

Measured ECE runs 0.27–0.46. `tile` at severity 4 has **AUROC 0.661** yet
**accuracy exactly 0.500** and **macro-F1 0.3333** across all five seeds, with
zero variance: the signature of a constant predictor. The oracle scores each
candidate view by thresholded accuracy, so it reported **0.0 pp headroom** for
those five cells — the only five of sixty that failed the GO threshold.

That is a measurement artifact, not an absence of information. The ranking
signal exists; the decision rule discards it.

The threshold is not confined to the oracle. Eight call sites apply `>= 0.5`:

    baselines/cascade.py:115         stage exit decisions
    experiments/oracle_crop.py:153   full-image baseline
    experiments/oracle_crop.py:186   per-view oracle scoring
    experiments/oracle_crop.py:218   mask-centroid upper bound
    metrics.py:132                   evaluate(), used by every experiment
    restoration/consistency.py:97    the agreement signal
    rl/inference.py:41               ViewPrediction.label -> the RL reward

The last one matters most: the agent's reward is `correct`/`incorrect` decided
by this threshold, so an uncalibrated threshold teaches the policy the wrong
objective. The Pareto sweep costs ~6.6 h per category-seed; running it against a
bad reward risks repeating Phase 2, where 18 hyperparameter configurations were
swept against an environment in which nothing was learning.

### 2. An underpowered category

`toothbrush` carries the 1.08% defect-area point on 12 test images, giving a
±0.18 spread. `pill` sits at 1.03% — the same point on the spectrum — with 167
test images and 8 defect types.

### 3. A failed claim left uncharacterised

The consistency signal (spec §3, §7.4) reports flag recall 0.207: 79% of errors
are never flagged. Both correlations carry the predicted sign and flagged cases
are 1.8x more likely to be wrong, so the signal is real but the binary flag is
the wrong instrument.

## Approach

Post-hoc calibration fitted on the validation split. No retraining: temperature
scaling and threshold selection are fitted on held-out data the model never
trained on, are standard practice, and cost ~15 minutes to recompute rather than
2.4 hours per attempt.

Rejected alternatives:

- **Keep 0.5, add AUROC-based headroom as a second column.** Least invasive, but
  the accuracy numbers stay misleading and the RL reward keeps a bad threshold.
- **Retrain with adjusted class weighting.** Attacks the cause, but costs a full
  retrain per attempt with no guarantee of better convergence, and a
  well-calibrated model is not what class weighting produces.

## Design

### `src/activevision/calibration.py`

One new module, one frozen dataclass, no state.

```python
@dataclass(frozen=True)
class Calibration:
    temperature: float   # >0; 1.0 is the identity
    threshold: float     # in (0, 1)

    def apply(self, prob: np.ndarray) -> np.ndarray:
        """Temperature-scaled probabilities. Monotone, so AUROC is unchanged."""

    def predict(self, prob: np.ndarray) -> np.ndarray:
        """Binary labels under the fitted threshold."""


def fit_calibration(prob: np.ndarray, label: np.ndarray) -> Calibration:
    """Fit temperature by NLL, then threshold by macro-F1, both on val."""


IDENTITY = Calibration(temperature=1.0, threshold=0.5)
```

Temperature is fitted on logits (`z = log(p/(1-p))`, calibrated
`p' = sigmoid(z/T)`) by minimising negative log-likelihood over a bounded scalar
search. Being strictly monotone, it cannot change AUROC — only ECE and the
meaning of the threshold.

Threshold is then selected on the calibrated probabilities to maximise macro-F1,
which is already the project's balance-robust metric, with ties broken toward
0.5 so the fit degrades gracefully toward current behaviour.

`IDENTITY` is the explicit escape hatch: every consumer accepts a `Calibration`
and defaults to `IDENTITY`, so existing behaviour is reproducible and the change
is opt-in per call site.

### Where it is fitted and stored

`train_baseline` fits one `Calibration` per (category, seed, severity) on the
**validation** split after training, and writes it into the checkpoint
alongside the weights. Fitting per severity matters: a model's miscalibration
under heavy blur is not the same as its miscalibration on clean images.

Storing it in the checkpoint means every downstream consumer — oracle, cascade,
compare_baselines, consistency, and the RL environment — loads it with the model
rather than re-deriving it, so no two stages can disagree about the decision
rule.

### Consumers

Each of the eight call sites takes a `Calibration` and applies `predict` instead
of `>= 0.5`. `metrics.evaluate()` gains a `calibration` parameter defaulting to
`IDENTITY`, so ECE is computed on calibrated probabilities where one is supplied.

`rl/inference.py:41` is the sensitive one: `ViewPrediction.label` feeds the
reward, so the environment must carry the same calibration the classifier was
fitted with.

### Category addition

Add `pill` to `configs/mvtec.yaml`, keeping `toothbrush`. Five categories:
`screw` 0.29%, `pill` 1.03%, `toothbrush` 1.08%, `zipper` 2.35%, `tile` 7.93%.
`toothbrush` is retained deliberately as a genuine small-data case, reported with
its wide error bars rather than hidden.

### Consistency: continuous score

Replace the binary flag with a continuous unreliability score combining the two
signals already measured to carry the predicted sign — restoration disagreement
and probability spread. Report a precision-recall curve and the
score-versus-error correlation rather than a single operating point.

The binary flag at its current threshold is retained as one point on that curve,
so the existing result stays comparable rather than being silently replaced.

## Testing

- Temperature scaling leaves AUROC bit-identical (monotonicity).
- `IDENTITY` reproduces current predictions exactly at every call site.
- Fitted temperature reduces ECE on held-out data.
- `fit_calibration` on a deliberately miscalibrated synthetic distribution
  recovers a temperature in the expected direction.
- Threshold selection ties break toward 0.5.
- A constant-predictor input (the `tile` sev-4 case) yields a threshold that
  separates, not 0.5.
- Calibration round-trips through checkpoint save/load.

## Sequencing

1. Calibration module and tests.
2. Wire the eight call sites; run the suite.
3. Add `pill`; retrain 5 seeds (~40 min).
4. Re-run baseline + oracle under calibration (~30 min).
5. Cheap stages: cascade, compare_baselines, consistency (~2.5 h).
6. Consistency score rework.
7. Rewrite RESULTS.md for Phase 3.
8. Overnight: Pareto F-vs-G sweep with seeds.

## Explicitly out of scope

- **Closing the 24 pp policy-to-oracle gap.** Testing whether more than 234 PPO
  updates closes it is a full sweep re-run per point. Stated as a limitation.
- **Retraining to fix calibration at source.**
- **The four untested degradation axes** beyond what `compare_baselines` covers.
