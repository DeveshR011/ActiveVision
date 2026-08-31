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

The non-training pipeline now merges the inspection ledger and candidate-level
restoration outcomes into one schema. It prices each row under resident and
swapped hardware profiles. A deterministic source hash assigns the image and
all of its candidate actions to one split.

`activevision.experiments.split_consistency` creates separate calibration and
test files for abstention. It groups copies of a source image across seeds and
severities before partitioning them.

## Phase B: held-out action value

The estimator contract in `activevision.decision.model` predicts the ledger's
utility target from named pre-action features. It excludes label, correctness,
post-action probability, outcome, risk reduction, and utility from the feature
matrix. The audit CLI validates all columns and splits without fitting the
estimator.

The first fitted baseline should use a small tabular model. It must report:

- held-out utility error and action-ranking regret;
- accuracy gain, harmful-action rate, compute cost, and action mix;
- category-held-out and seed-held-out results;
- the gap to STOP, the tuned cascade, and the label-aware oracle.

The implementable MVP uses two pre-action heads: expected utility and harmful
action probability. Both are fitted on development rows. A harm cutoff is
selected on calibration rows only, with STOP as the fail-closed fallback and a
finite-sample upper bound enforced before test evaluation. This is necessary
because an additive utility-only model cannot express the observed
state-by-action interactions.

The project should stop before PPO if a held-out greedy value policy cannot beat
the tuned cascade or if the oracle action value leaves no useful margin.

## Phase C: sequential policy

PPO receives training authorization only after Phase B passes. Its observation
includes remaining budget, remaining steps, target risk, review cost, and the
active hardware price profile. MaskablePPO rejects actions that exceed the
budget, revisit one view-resolution pair, repeat a resolution, or invoke a
restoration tier that the episode has reached.

The protocol runner fits and evaluates the VOI estimator before it can launch
PPO. The gate checks held-out gain over STOP and the tuned cascade, harmful
restoration reduction, all category-held-out folds, the calibrated abstention
target, and measured sequential-oracle headroom. It verifies the frozen ledger,
protocol, and fitted-model hashes before applying those checks. Missing evidence
produces a `NO_GO` artifact.

The MVP uses the estimator as a gate, not yet as an imitation initializer. A
future research extension will use its action ranking as a behavior-cloning or
policy-initialisation target. PPO can then study effects that one-step ranking
cannot represent, such as taking a wide crop before a tighter crop. Sequential
restoration remains in that research direction, but is masked in the MVP until
post-crop restoration counterfactuals have been collected.

## Terminal decisions

The MVP controller ends with a normal or defective prediction. A separate
post-policy abstention layer may route the result to review. Validation data
selects a review threshold for a declared target risk; test data measures
automated coverage, selective risk, review load, and class-specific recall.
Making REVIEW a controller action remains a preserved research extension.

## Claims and boundaries

The project may claim a counterfactual action-value method after it reports a
held-out estimator. The current label-aware ledger supports an oracle ceiling
and target audit only. It does not support an implementable VOI-policy claim.

The current diffusion disagreement threshold remains a negative result. Future
work may use its continuous score as a policy feature or review ranker, but
must evaluate those uses on held-out data.

The default protocol generates inference artifacts and stops at
`READY_FOR_TRAINING`. `-StartTraining` authorises the VOI fit. PPO starts only
after the separate frozen VOI gate passes.
