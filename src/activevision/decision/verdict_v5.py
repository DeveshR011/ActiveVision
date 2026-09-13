"""Inspection verdicts with explicit missing research/deployment evidence."""

import numpy as np


def inspection_verdict(outcomes, rules, *, min_sources, context):
    if min_sources < 1 or context not in ("first_sealed_evaluation", "corrective"):
        raise ValueError("invalid minimum source count or evaluation context")
    required = {"sample_id", "voi", "stop", "cascade", "harm"}
    if required - set(outcomes) or outcomes.empty or outcomes[list(required)].isna().any().any():
        raise ValueError("missing paired inspection outcomes")
    columns = ["voi", "stop", "cascade", "harm"]
    if not np.isfinite(outcomes[columns].to_numpy(float)).all():
        raise ValueError("non-finite inspection metrics")
    if not outcomes.harm.between(0, 1).all():
        raise ValueError("invalid measured harm probabilities")
    by_source = outcomes.groupby("sample_id")[columns].mean()
    metrics = by_source.mean()
    values = {"gain_over_stop": float(metrics.voi - metrics.stop),
              "gain_over_cascade": float(metrics.voi - metrics.cascade),
              "harmful_action_rate": float(metrics.harm), "sources": len(by_source)}
    checks = [
        {"name": "gain_over_stop", "actual": values["gain_over_stop"], "required": rules.min_gain_over_stop,
         "passed": values["gain_over_stop"] >= rules.min_gain_over_stop},
        {"name": "gain_over_cascade", "actual": values["gain_over_cascade"], "required": rules.min_gain_over_cascade,
         "passed": values["gain_over_cascade"] >= rules.min_gain_over_cascade},
        {"name": "harmful_action_rate", "actual": values["harmful_action_rate"], "required": rules.max_harmful_action_rate,
         "passed": values["harmful_action_rate"] <= rules.max_harmful_action_rate},
        {"name": "confirmation_sources", "actual": len(by_source), "required": min_sources,
         "passed": len(by_source) >= min_sources},
    ]
    inspection_passed = all(check["passed"] for check in checks)
    # Initial-inspection outcomes cannot establish these quantities. Their absence
    # is an explicit incomplete check, never inferred from a good inspection score.
    research_missing = ["restoration_harm_reduction", "restoration_state_coverage",
                        "restoration_states_per_category_profile", "sequential_oracle_headroom"]
    if rules.require_all_category_folds:
        research_missing.append("category_heldout_folds")
    research_checks = [{"name": name, "passed": False, "actual": None,
                        "status": "MISSING_EVIDENCE"} for name in research_missing]
    deployment_checks = [{"name": name, "passed": False, "actual": None,
                          "status": "MISSING_EVIDENCE"} for name in ("test_selective_risk", "test_coverage")]
    research_authorized = inspection_passed and all(c["passed"] for c in research_checks)
    deployment_authorized = research_authorized and all(c["passed"] for c in deployment_checks)
    first = context == "first_sealed_evaluation"
    return {"status": "V5_RESULTS_VERDICT", "inspection_status": "PASS" if inspection_passed else "NO_GO",
            "inspection_comparison_passed": inspection_passed, "inspection_checks": checks,
            "metrics": values, "risk_interpretation": "measured_source_mean_not_deployment_certification",
            "evaluation_context": context,
            "inspection_evidence_status": "FIRST_SEALED" if first else "CORRECTIVE",
            "research_status": "AUTHORIZED" if research_authorized else "BLOCKED_MISSING_EVIDENCE",
            "research_checks": research_checks, "research_training_authorized": research_authorized,
            "ppo_authorized": research_authorized, "deployment_checks": deployment_checks,
            "deployment_status": "AUTHORIZED" if deployment_authorized else "BLOCKED_MISSING_EVIDENCE",
            "deployment_authorized": deployment_authorized,
            "publication_claim_authorized": first and research_authorized and deployment_authorized}
