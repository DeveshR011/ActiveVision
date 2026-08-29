"""Frozen go/no-go evaluation for VOI, abstention, and PPO escalation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from activevision.decision.protocol import GoNoGoRules


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    actual: float | bool | None
    required: float | bool
    detail: str


def evaluate_go_no_go(
    *,
    rules: GoNoGoRules,
    test_metrics: dict[str, float],
    category_folds: dict[str, dict[str, float]],
    cascade_objective: float,
    initial_observation_cost: float,
    cost_weight: float,
    risk_selection: dict[str, object] | None,
    sequential_oracle_gain: float | None,
) -> tuple[bool, list[dict[str, object]]]:
    """Apply rules frozen before model fitting and return an auditable verdict."""
    stop_objective = test_metrics["mean_stop_correct"] - cost_weight * initial_observation_cost
    voi_objective = (
        test_metrics["mean_stop_correct"]
        + test_metrics["gain_over_stop"]
        - cost_weight * initial_observation_cost
    )
    category_passed = bool(category_folds) and all(
        values["gain_over_stop"] >= rules.min_gain_over_stop
        for values in category_folds.values()
    )
    risk_supported = bool(risk_selection and risk_selection.get("supported"))
    risk_value = (
        float(risk_selection["evaluation_selective_risk"])
        if risk_supported and risk_selection.get("evaluation_selective_risk") is not None
        else None
    )
    coverage = (
        float(risk_selection["evaluation_coverage"])
        if risk_supported and risk_selection.get("evaluation_coverage") is not None
        else None
    )
    checks = [
        GateCheck(
            "gain_over_stop",
            test_metrics["gain_over_stop"] >= rules.min_gain_over_stop,
            test_metrics["gain_over_stop"],
            rules.min_gain_over_stop,
            "held-out VOI utility gain over STOP",
        ),
        GateCheck(
            "gain_over_cascade",
            voi_objective - cascade_objective >= rules.min_gain_over_cascade,
            voi_objective - cascade_objective,
            rules.min_gain_over_cascade,
            f"VOI objective {voi_objective:.6f}; cascade {cascade_objective:.6f}; stop {stop_objective:.6f}",
        ),
        GateCheck(
            "harmful_action_rate",
            test_metrics["harmful_action_rate"] <= rules.max_harmful_action_rate,
            test_metrics["harmful_action_rate"],
            rules.max_harmful_action_rate,
            "expected harmful rate among selected actions",
        ),
        GateCheck(
            "restoration_harm_reduction",
            test_metrics["restoration_harm_reduction"]
            >= rules.min_restoration_harm_reduction,
            test_metrics["restoration_harm_reduction"],
            rules.min_restoration_harm_reduction,
            "reduction versus ungated restoration candidates",
        ),
        GateCheck(
            "category_heldout_folds",
            category_passed if rules.require_all_category_folds else True,
            category_passed,
            rules.require_all_category_folds,
            f"{sum(v['gain_over_stop'] >= rules.min_gain_over_stop for v in category_folds.values())}/{len(category_folds)} folds pass",
        ),
        GateCheck(
            "sequential_oracle_headroom",
            sequential_oracle_gain is not None
            and sequential_oracle_gain >= rules.min_sequential_oracle_gain,
            sequential_oracle_gain,
            rules.min_sequential_oracle_gain,
            "PPO requires measured sequential headroom over greedy VOI",
        ),
        GateCheck(
            "test_selective_risk",
            risk_value is not None and risk_value <= rules.max_test_selective_risk,
            risk_value,
            rules.max_test_selective_risk,
            "frozen calibration threshold evaluated on untouched test data",
        ),
        GateCheck(
            "test_coverage",
            coverage is not None and coverage >= rules.min_test_coverage,
            coverage,
            rules.min_test_coverage,
            "automated coverage at the frozen review threshold",
        ),
    ]
    return all(check.passed for check in checks), [asdict(check) for check in checks]
