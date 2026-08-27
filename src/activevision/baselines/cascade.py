"""Baseline E: tuned early-exit confidence cascade (spec section 5).

BranchyNet / Shallow-Deep Networks lineage. Stages run in ascending cost order;
each stage exits early if its confidence clears that stage's threshold, and the
final stage always exits. Cost is the sum of the stages actually executed, in
the same base-forward-pass units the RL agent is charged, so the two are
directly comparable on one Pareto plot.

Everything here operates on **precomputed per-stage predictions**, which keeps
it a pure function of numpy arrays. That matters for two reasons: threshold
tuning becomes a fast grid search over cached logits instead of thousands of
GPU passes, and the exit logic can be asserted against hand-computed cases.

Spec section 5 calls this "the real competitor, not a strawman". A cascade with
hand-picked thresholds *is* a strawman, so :func:`tune_thresholds` fits them on
validation data and :func:`pareto_frontier` reports the whole accuracy/cost
trade-off rather than a single flattering operating point.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from activevision.calibration import IDENTITY, Calibration

from activevision.metrics import ClassificationReport, evaluate


@dataclass(frozen=True)
class CascadeResult:
    """Outcome of running a cascade over one dataset."""

    predictions: np.ndarray
    probs: np.ndarray
    stage_used: np.ndarray
    mean_cost: float
    exit_rates: tuple[float, ...]
    calibration: Calibration = IDENTITY

    def report(self, labels: np.ndarray, n_bins: int = 15) -> ClassificationReport:
        """Score the cascade's final predictions."""
        return evaluate(labels, self.probs, n_bins=n_bins, calibration=self.calibration)


def stage_costs(
    resolutions: tuple[int, ...], base_resolution: int
) -> tuple[float, ...]:
    """Per-stage cost in base-forward-pass units.

    Compute scales with pixel count, so a stage at half the side length costs a
    quarter. Identical convention to
    :func:`activevision.rl.reward.action_cost`, which is what makes the cascade
    and the RL agent plottable on one axis.
    """
    if base_resolution <= 0:
        raise ValueError(f"base_resolution must be positive, got {base_resolution}")
    if any(r <= 0 for r in resolutions):
        raise ValueError(f"resolutions must be positive, got {resolutions}")
    return tuple(
        float(r * r) / float(base_resolution * base_resolution) for r in resolutions
    )


def run_cascade(
    stage_probs: np.ndarray,
    thresholds: tuple[float, ...],
    costs: tuple[float, ...],
    calibration: Calibration | None = None,
) -> CascadeResult:
    """Run the early-exit cascade over precomputed per-stage probabilities.

    Args:
        stage_probs: ``(n_samples, n_stages)`` array of P(defect) per stage,
            with stages ordered cheapest first.
        thresholds: One confidence threshold per **non-final** stage, so
            ``len(thresholds) == n_stages - 1``. The final stage always exits.
        costs: Per-stage cost, same length as the stage axis.
        calibration: Decision rule for the final label. Defaults to a bare
            ``>= 0.5``. Note this governs the *label*, not the exit rule --
            stage exits compare confidence against `thresholds`.

    Returns:
        A :class:`CascadeResult`. ``stage_used`` is the zero-based index of the
        stage that produced each sample's answer, and ``mean_cost`` sums every
        stage executed up to and including it.

    Raises:
        ValueError: On a shape mismatch or an out-of-range threshold.
    """
    stage_probs = np.asarray(stage_probs, dtype=np.float64)
    if stage_probs.ndim != 2:
        raise ValueError(
            f"stage_probs must be 2-D (n_samples, n_stages), got {stage_probs.shape}"
        )
    n_samples, n_stages = stage_probs.shape
    if n_samples == 0:
        raise ValueError("stage_probs must contain at least one sample")
    if len(thresholds) != n_stages - 1:
        raise ValueError(
            f"need one threshold per non-final stage: {n_stages - 1} expected, "
            f"got {len(thresholds)}. The final stage always exits, so it has no threshold."
        )
    if len(costs) != n_stages:
        raise ValueError(
            f"need one cost per stage: {n_stages} expected, got {len(costs)}"
        )
    for threshold in thresholds:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"thresholds must lie in [0, 1], got {threshold}")

    confidence = np.maximum(stage_probs, 1.0 - stage_probs)

    # Exit at the first stage clearing its threshold; the final stage catches
    # everything that survives, so no sample can escape without an answer.
    stage_used = np.full(n_samples, n_stages - 1, dtype=np.int64)
    settled = np.zeros(n_samples, dtype=bool)
    for stage, threshold in enumerate(thresholds):
        exits_here = (~settled) & (confidence[:, stage] >= threshold)
        stage_used[exits_here] = stage
        settled |= exits_here

    rows = np.arange(n_samples)
    probs = stage_probs[rows, stage_used]
    cumulative = np.cumsum(np.asarray(costs, dtype=np.float64))
    mean_cost = float(cumulative[stage_used].mean())

    return CascadeResult(
        predictions=(calibration or IDENTITY).predict(probs),
        probs=probs,
        stage_used=stage_used,
        mean_cost=mean_cost,
        exit_rates=tuple(
            float((stage_used == stage).mean()) for stage in range(n_stages)
        ),
        calibration=calibration or IDENTITY,
    )


def tune_thresholds(
    stage_probs: np.ndarray,
    labels: np.ndarray,
    costs: tuple[float, ...],
    cost_weight: float = 0.05,
    grid: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 1.01),
    calibration: Calibration | None = None,
) -> tuple[float, ...]:
    """Fit exit thresholds on held-out data by exhaustive grid search.

    Selects the thresholds maximising ``accuracy - cost_weight * mean_cost``,
    the same objective the RL agent optimises, so neither method is handed a
    different definition of "good".

    Args:
        stage_probs: ``(n_samples, n_stages)`` validation probabilities.
        labels: ``(n_samples,)`` ground truth.
        costs: Per-stage cost.
        cost_weight: Price per unit of compute. Sweep this to trace the
            cascade's Pareto curve.
        grid: Candidate thresholds. A value above 1.0 is included deliberately
            so "never exit early at this stage" is reachable.

    Returns:
        The best threshold per non-final stage.
    """
    n_stages = np.asarray(stage_probs).shape[1]
    if n_stages < 2:
        return ()

    best_score = -np.inf
    best: tuple[float, ...] = tuple(1.01 for _ in range(n_stages - 1))
    for candidate in itertools.product(grid, repeat=n_stages - 1):
        clipped = tuple(min(1.0, value) for value in candidate)
        result = run_cascade(stage_probs, clipped, costs, calibration=calibration)
        accuracy = float((result.predictions == labels).mean())
        score = accuracy - cost_weight * result.mean_cost
        if score > best_score:
            best_score = score
            best = clipped
    return best


def pareto_frontier(
    stage_probs: np.ndarray,
    labels: np.ndarray,
    costs: tuple[float, ...],
    cost_weights: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8),
    grid: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 1.01),
    calibration: Calibration | None = None,
) -> list[dict[str, object]]:
    """Trace the cascade's accuracy/compute trade-off.

    Reporting the whole curve rather than one operating point is what keeps
    this an honest competitor: the RL agent's curve has to beat the cascade's
    curve, not just one conveniently-chosen cascade.
    """
    rows: list[dict[str, object]] = []
    for cost_weight in cost_weights:
        thresholds = tune_thresholds(
            stage_probs, labels, costs, cost_weight, grid, calibration
        )
        result = run_cascade(stage_probs, thresholds, costs, calibration=calibration)
        report = result.report(labels)
        rows.append(
            {
                "cost_weight": cost_weight,
                "thresholds": thresholds,
                "accuracy": report.accuracy,
                "macro_f1": report.macro_f1,
                "auroc": report.auroc,
                "ece": report.ece,
                "mean_cost": result.mean_cost,
                "exit_rates": result.exit_rates,
            }
        )
    return rows
