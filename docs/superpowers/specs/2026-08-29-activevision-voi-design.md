# ActiveVision-VOI: budgeted counterfactual inspection

## Purpose

ActiveVision measures crop headroom, detector calibration, restoration
divergence, and hardware cost. The next phase uses those measurements to answer
one question: which available inspection action earns its cost for the current
image?

The system starts from a cheap full-frame prediction. It can stop, inspect a
crop, raise resolution, restore the current view, or send the image for human
review. A controller chooses among those actions under a compute budget.

## Decision target

For state `s` and action `a`, define one-step value as:

```text
utility(s, a) = correctness_after - correctness_before
                - cost_weight * measured_action_cost
```

The offline ledger stores the label-derived utility as a training target and
oracle ceiling. An inference-time policy may use image features, prediction
history, action identity, and budget. It may not use `label`, correctness,
outcome, risk reduction, or measured utility.

The implementation rejects a label-derived score unless the caller marks the
selection as an oracle. This prevents an offline ceiling from acquiring a
deployable-policy label through a reporting mistake.

## Existing components and new roles

| Existing component | Role in ActiveVision-VOI |
|---|---|
| Calibrated classifier | Supplies probability, confidence, entropy, and embeddings. |
| Shared crop grid | Defines actions for the environment, oracle, and ledger. |
| Restoration tiers | Supply candidate counterfactual views at measured prices. |
| Consistency score | Supplies a continuous risk feature for review prioritisation. |
| Tuned cascade | Sets the deterministic cost-aware baseline. |
| Oracle crop experiment | Measures the ceiling of the inspection action space. |
| PPO environment | Supports sequential decisions after one-step value proves useful. |

## Phase A: non-training evidence

`activevision.experiments.action_ledger` enumerates each action available after
the mandatory cheap observation. It runs on validation images and writes one
atomic block per category, split seed, and severity. Each row records the
before and after predictions, correctness transition, measured cost, and
utility target.

`activevision.experiments.restoration_divergence` now writes candidate-level
restoration outcomes. The four labels are `helpful`, `harmful`,
`stable_correct`, and `stable_wrong`. Aggregate divergence remains available
under its original artifact path.

`activevision.experiments.risk_coverage` converts a continuous risk score into
risk versus automated coverage. A run without separate calibration data stays
descriptive and fits no threshold. A thresholded run requires distinct
calibration and evaluation files. The current bound uses Hoeffding's inequality
and does not claim exact conformal coverage.

## Phase B: held-out action value

A future value estimator will predict the ledger's utility target from
pre-action features. The protocol must split by category or source image before
fitting. Rows from one image cannot appear on both sides of the split because
their action candidates share the same detector state and label.

The first fitted baseline should use a small tabular model. It must report:

- held-out utility error and action-ranking regret;
- accuracy gain, harmful-action rate, compute cost, and action mix;
- category-held-out and seed-held-out results;
- the gap to STOP, the tuned cascade, and the label-aware oracle.

The project should stop before PPO if a held-out greedy value policy cannot beat
the tuned cascade or if the oracle action value leaves no useful margin.

## Phase C: sequential policy

PPO receives training authorization only after Phase B passes. Its observation
adds remaining budget and the active hardware price profile. A policy can then
condition its decisions on resident or load-swapped restoration cost.

The value estimator supplies an imitation target for policy initialisation. PPO
then learns effects that one-step ranking cannot represent, such as taking a
wide crop before a tighter crop or using restoration before changing scale.

## Terminal decisions

The controller ends an episode with one of three decisions: normal, defective,
or review. Validation data selects a review threshold for a declared target
risk. Test data measures automated coverage, selective risk, review load, and
class-specific recall under that frozen threshold.

## Claims and boundaries

The project may claim a counterfactual action-value method after it reports a
held-out estimator. The current label-aware ledger supports an oracle ceiling
and target audit only. It does not support an implementable VOI-policy claim.

The current diffusion disagreement threshold remains a negative result. Future
work may use its continuous score as a policy feature or review ranker, but
must evaluate those uses on held-out data.

The training gate remains unchanged. The default protocol may generate
inference artifacts and stop at `READY_FOR_TRAINING`; only `-StartTraining`
authorises PPO.
