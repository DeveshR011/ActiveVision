"""Evaluate the frozen VOI go/no-go rules before any PPO launch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.decision.attempts import record_evaluation_attempt
from activevision.decision.gates import authorization_verdicts, evaluate_go_no_go
from activevision.decision.protocol import load_voi_protocol
from activevision.rl.config import load_rl_config
from activevision.rl.reward import action_cost


def _paired_cascade_objective(
    path: Path, *, ledger_hash: str, protocol_hash: str, cost_weight: float
) -> float:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    hashes = artifact.get("input_hashes") or {}
    if (
        artifact.get("status") != "PAIRED_CASCADE_EVALUATED"
        or artifact.get("population") != "frozen_voi_test_sources"
        or hashes.get("ledger") != ledger_hash
        or hashes.get("protocol") != protocol_hash
        or float(artifact.get("cost_weight", -1.0)) != cost_weight
    ):
        raise ValueError("paired cascade does not match the frozen VOI population")
    return float(artifact["objective"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol.yaml"))
    parser.add_argument("--frozen-protocol", type=Path, default=Path("outputs/mvtec/voi_protocol_v4.json"))
    parser.add_argument("--model-summary", type=Path, default=Path("outputs/mvtec/voi_model_audit.json"))
    parser.add_argument("--ledger", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv"))
    parser.add_argument("--cascade", type=Path, default=Path("outputs/mvtec/paired_cascade.json"))
    parser.add_argument("--risk", type=Path, default=Path("outputs/mvtec/risk_coverage_diffusion_calibrated.json"))
    parser.add_argument("--sequential-oracle", type=Path, default=Path("outputs/mvtec/sequential_oracle.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mvtec/voi_go_no_go.json"))
    parser.add_argument(
        "--attempt-registry",
        type=Path,
        default=Path("artifacts/voi_evaluation_attempts_v4.json"),
    )
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)

    protocol = load_voi_protocol(args.protocol)
    summary = json.loads(args.model_summary.read_text(encoding="utf-8"))
    if summary.get("status") != "VOI_MODEL_FITTED_AND_EVALUATED":
        raise ValueError("VOI gate requires a fitted-and-evaluated model summary")
    ledger_hash = sha256_file(args.ledger)
    protocol_hash = sha256_file(args.protocol)
    frozen = json.loads(args.frozen_protocol.read_text(encoding="utf-8"))
    frozen_hashes = frozen.get("input_hashes") or {}
    if (
        frozen.get("status") != "VOI_PROTOCOL_FROZEN_TRAINING_NOT_STARTED"
        or frozen_hashes.get("protocol") != protocol_hash
        or frozen_hashes.get("unified_ledger") != ledger_hash
        or summary.get("input_sha256") != ledger_hash
    ):
        raise ValueError("VOI gate inputs do not match the frozen protocol hashes")
    model_path = Path(str(summary.get("model_output") or ""))
    if not model_path.is_file() or summary.get("model_sha256") != sha256_file(model_path):
        raise ValueError("VOI model artifact is missing or does not match its summary hash")
    risk = json.loads(args.risk.read_text(encoding="utf-8"))
    selection = next(
        (
            row
            for row in risk.get("selections", [])
            if float(row.get("target_risk", -1.0)) == protocol.target_risk
        ),
        None,
    )
    metrics = summary.get("metrics") or {}
    gate_profile = protocol.gate_hardware_profile
    test_metrics = metrics["hardware_profiles"][gate_profile]["test"]
    category_folds = metrics["category_heldout_hardware_profiles"][gate_profile]
    _, env_config, _ = load_rl_config(args.config)
    initial_cost = action_cost(
        env_config.start_resolution, env_config.base_resolution
    )
    voi_objective = (
        float(test_metrics["mean_stop_correct"])
        + float(test_metrics["gain_over_stop"])
        - protocol.cost_weight * initial_cost
    )
    sequential_gain = None
    sequential_hash = None
    if args.sequential_oracle.is_file():
        sequential = json.loads(args.sequential_oracle.read_text(encoding="utf-8"))
        sequential_inputs = sequential.get("input_hashes") or {}
        if (
            sequential.get("status") != "SEQUENTIAL_ORACLE_EVALUATED"
            or sequential.get("population") != "frozen_voi_test_sources"
            or sequential_inputs.get("ledger") != ledger_hash
            or sequential_inputs.get("protocol") != protocol_hash
        ):
            raise ValueError("sequential oracle does not match the frozen VOI population")
        sequential_gain = float(sequential["sequential_objective"]) - voi_objective
        sequential_hash = sha256_file(args.sequential_oracle)

    _, checks = evaluate_go_no_go(
        rules=protocol.go_no_go,
        test_metrics=test_metrics,
        category_folds=category_folds,
        cascade_objective=_paired_cascade_objective(
            args.cascade,
            ledger_hash=ledger_hash,
            protocol_hash=protocol_hash,
            cost_weight=protocol.cost_weight,
        ),
        initial_observation_cost=initial_cost,
        cost_weight=protocol.cost_weight,
        risk_selection=selection,
        sequential_oracle_gain=sequential_gain,
    )
    research_authorized, deployment_authorized = authorization_verdicts(checks)
    if research_authorized and deployment_authorized:
        status = "RESEARCH_AND_DEPLOYMENT_GO"
    elif research_authorized:
        status = "RESEARCH_GO_DEPLOYMENT_BLOCKED"
    else:
        status = "RESEARCH_NO_GO"
    model_hash = sha256_file(model_path)
    model_summary_hash = sha256_file(args.model_summary)
    gate_payload = {
            "status": status,
            "research_training_authorized": research_authorized,
            "deployment_authorized": deployment_authorized,
            "restoration_claim_authorized": bool(
                test_metrics.get("restoration_usefulness_demonstrated", False)
            ),
            "gate_hardware_profile": gate_profile,
            # Compatibility for the protocol runner and existing consumers.
            "ppo_authorized": research_authorized,
            "training_performed": False,
            "input_model_training_performed": bool(summary.get("training_performed")),
            "checks": checks,
            "input_hashes": {
                "protocol": protocol_hash,
                "frozen_protocol": sha256_file(args.frozen_protocol),
                "model_summary": model_summary_hash,
                "model": model_hash,
                "ledger": ledger_hash,
                "cascade": sha256_file(args.cascade),
                "risk": sha256_file(args.risk),
                "sequential_oracle": sequential_hash,
            },
            "provenance": experiment_provenance(args.config, experiment="evaluate_voi_gate"),
        }
    evaluation_context, registry = record_evaluation_attempt(
        args.attempt_registry,
        protocol_hash=protocol_hash,
        population_hash=ledger_hash,
        model_hash=model_hash,
        model_summary_hash=model_summary_hash,
        gate_status=status,
    )
    gate_payload["evaluation_context"] = evaluation_context
    gate_payload["publication_confirmatory"] = evaluation_context == "confirmatory"
    gate_payload["attempt_registry"] = str(args.attempt_registry)
    gate_payload["attempt_index"] = len(registry["attempts"])
    atomic_write_json(args.output, gate_payload)
    print(
        "Research training: "
        + ("AUTHORIZED" if research_authorized else "BLOCKED")
    )
    print(
        "Autonomous deployment: "
        + ("AUTHORIZED" if deployment_authorized else "BLOCKED")
    )
    for check in checks:
        print(f"  [{'PASS' if check['passed'] else 'FAIL'}] {check['name']}: {check['actual']}")
    return 0 if research_authorized or args.report_only else 2


if __name__ == "__main__":
    raise SystemExit(main())
