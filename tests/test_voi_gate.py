from __future__ import annotations

from activevision.decision.gates import authorization_verdicts, evaluate_go_no_go
from activevision.decision.protocol import GoNoGoRules


def rules() -> GoNoGoRules:
    return GoNoGoRules(
        min_gain_over_stop=0.01,
        min_gain_over_cascade=0.005,
        max_harmful_action_rate=0.10,
        min_restoration_harm_reduction=0.25,
        min_restoration_state_coverage=0.03,
        min_restoration_states_per_category_profile=3,
        min_sequential_oracle_gain=0.02,
        max_test_selective_risk=0.10,
        min_test_coverage=0.50,
        require_all_category_folds=True,
    )


def passing_metrics() -> dict[str, float]:
    return {
        "mean_stop_correct": 0.80,
        "gain_over_stop": 0.04,
        "harmful_action_rate": 0.05,
        "restoration_harm_reduction": 0.50,
        "restoration_state_coverage": 0.10,
        "min_restoration_states_per_category_profile": 4.0,
    }


def test_all_frozen_voi_rules_can_pass() -> None:
    passed, checks = evaluate_go_no_go(
        rules=rules(),
        test_metrics=passing_metrics(),
        category_folds={"a": {"gain_over_stop": 0.02}, "b": {"gain_over_stop": 0.03}},
        cascade_objective=0.79,
        initial_observation_cost=0.25,
        cost_weight=0.05,
        risk_selection={
            "supported": True,
            "evaluation_selective_risk": 0.08,
            "evaluation_coverage": 0.60,
        },
        sequential_oracle_gain=0.03,
    )
    assert passed
    assert all(check["passed"] for check in checks)


def test_missing_sequential_oracle_and_threshold_block_ppo() -> None:
    passed, checks = evaluate_go_no_go(
        rules=rules(),
        test_metrics=passing_metrics(),
        category_folds={"a": {"gain_over_stop": 0.02}},
        cascade_objective=0.79,
        initial_observation_cost=0.25,
        cost_weight=0.05,
        risk_selection={"supported": False},
        sequential_oracle_gain=None,
    )
    failed = {check["name"] for check in checks if not check["passed"]}
    assert not passed
    assert failed == {
        "sequential_oracle_headroom",
        "test_selective_risk",
        "test_coverage",
    }


def test_abstention_blocks_deployment_without_blocking_research_training() -> None:
    _, checks = evaluate_go_no_go(
        rules=rules(),
        test_metrics=passing_metrics(),
        category_folds={"a": {"gain_over_stop": 0.02}},
        cascade_objective=0.79,
        initial_observation_cost=0.25,
        cost_weight=0.05,
        risk_selection={"supported": False},
        sequential_oracle_gain=0.03,
    )
    research, deployment = authorization_verdicts(checks)
    assert research
    assert not deployment


def test_research_failure_also_blocks_deployment() -> None:
    _, checks = evaluate_go_no_go(
        rules=rules(),
        test_metrics=passing_metrics(),
        category_folds={"a": {"gain_over_stop": 0.02}},
        cascade_objective=0.79,
        initial_observation_cost=0.25,
        cost_weight=0.05,
        risk_selection={
            "supported": True,
            "evaluation_selective_risk": 0.08,
            "evaluation_coverage": 0.60,
        },
        sequential_oracle_gain=None,
    )
    research, deployment = authorization_verdicts(checks)
    assert not research
    assert not deployment
