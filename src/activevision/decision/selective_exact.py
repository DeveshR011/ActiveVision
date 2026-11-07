"""Human-review thresholds from an exact binomial bound tested in a fixed sequence.

``selective.fit_selective_threshold`` keeps the largest coverage whose Hoeffding bound
meets the target. Hoeffding is loose at low error rates, and taking the best of many
thresholds spends the error allowance more than once. Here the thresholds are a grid
fixed before calibration, tested from the strictest upward with a one-sided
Clopper-Pearson bound at level ``delta``. The scan stops at the first failure, so the
accepted threshold is the last one before it (fixed-sequence testing).
"""

from __future__ import annotations

from scipy.stats import beta

from activevision.decision.selective import SelectiveThreshold, _arrays

THRESHOLD_GRID = tuple(round(0.01 * k, 2) for k in range(1, 51))  # risk score = 1 - confidence
MIN_ACCEPTED = 100


def clopper_pearson_upper(errors: int, n: int, delta: float) -> float:
    """One-sided (1 - delta) upper bound on a binomial error rate."""
    if n <= 0 or not 0 <= errors <= n:
        raise ValueError("need 0 <= errors <= n and n > 0")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
    return 1.0 if errors == n else float(beta.ppf(1 - delta, errors + 1, n - errors))


def fit_exact_selective_threshold(correct, risk_score, *, target_risk, delta=0.05,
                                  grid=THRESHOLD_GRID, min_accepted=MIN_ACCEPTED):
    """Largest grid threshold reached before the first bound above ``target_risk``.

    Grid points that accept fewer than ``min_accepted`` calibration states are skipped
    before testing starts; that uses only the scores, never the labels. Returns ``None``
    when the first tested threshold already fails.
    """
    if not 0.0 < target_risk < 1.0:
        raise ValueError("target_risk must lie in (0, 1)")
    if list(grid) != sorted(set(grid)):
        raise ValueError("grid must be strictly increasing")
    correct, risk_score = _arrays(correct, risk_score)
    chosen, tested = None, []
    for threshold in grid:
        accepted = risk_score <= threshold
        n = int(accepted.sum())
        if n < min_accepted:
            continue
        errors = int((1 - correct[accepted]).sum())
        upper = clopper_pearson_upper(errors, n, delta)
        tested.append({"threshold": threshold, "accepted": n, "errors": errors, "risk_upper_bound": upper})
        if upper > target_risk:
            break
        chosen = SelectiveThreshold(threshold=float(threshold), target_risk=float(target_risk),
                                    empirical_risk=errors / n, risk_upper_bound=upper,
                                    coverage=n / len(correct), accepted=n, calibration_n=len(correct),
                                    delta=float(delta))
    return chosen, tested


def evaluate_threshold(threshold, correct, risk_score):
    """Measured selective risk and coverage of a frozen threshold on new data."""
    correct, risk_score = _arrays(correct, risk_score)
    accepted = threshold.accept(risk_score)
    n = int(accepted.sum())
    return {"evaluation_coverage": n / len(correct),
            "evaluation_selective_risk": float((1 - correct[accepted]).mean()) if n else None,
            "evaluation_accepted": n, "evaluation_n": len(correct)}
