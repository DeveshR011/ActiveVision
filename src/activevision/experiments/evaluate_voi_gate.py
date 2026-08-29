"""Evaluate the frozen VOI go/no-go rules before any PPO launch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.decision.gates import evaluate_go_no_go
from activevision.decision.protocol import load_voi_protocol
from activevision.rl.config import load_rl_config
from activevision.rl.reward import action_cost


def _weighted_cascade_objective(path: Path, cost_weight: float) -> float:
    table = pd.read_csv(path)
    operating = table[table["kind"] == "operating_point"].copy()
    if operating.empty or not {"accuracy", "mean_cost", "n"} <= set(operating):
        raise ValueError("cascade artifact has no weighted operating points")
    objective = operating["accuracy"] - cost_weight * operating["mean_cost"]
    return float((objective * operating["n"]).sum() / operating["n"].sum())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol.yaml"))
    parser.add_argument("--frozen-protocol", type=Path, default=Path("outputs/mvtec/voi_protocol_v1.json"))
    parser.add_argument("--model-summary", type=Path, default=Path("outputs/mvtec/voi_model_audit.json"))
    parser.add_argument("--ledger", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv"))
    parser.add_argument("--cascade", type=Path, default=Path("outputs/mvtec/cascade_baseline.csv"))
    parser.add_argument("--risk", type=Path, default=Path("outputs/mvtec/risk_coverage_diffusion_calibrated.json"))
    parser.add_argument("--sequential-oracle", type=Path, default=Path("outputs/mvtec/sequential_oracle_summary.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mvtec/voi_go_no_go.json"))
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
    sequential_gain = None
    sequential_hash = None
    if args.sequential_oracle.is_file():
        sequential = json.loads(args.sequential_oracle.read_text(encoding="utf-8"))
        sequential_gain = float(sequential["gain_over_greedy_voi"])
        sequential_hash = sha256_file(args.sequential_oracle)

    _, env_config, _ = load_rl_config(args.config)
    initial_cost = action_cost(
        env_config.start_resolution, env_config.base_resolution
    )
    metrics = summary.get("metrics") or {}
    passed, checks = evaluate_go_no_go(
        rules=protocol.go_no_go,
        test_metrics=metrics["test"],
        category_folds=metrics["category_heldout"],
        cascade_objective=_weighted_cascade_objective(args.cascade, protocol.cost_weight),
        initial_observation_cost=initial_cost,
        cost_weight=protocol.cost_weight,
        risk_selection=selection,
        sequential_oracle_gain=sequential_gain,
    )
    atomic_write_json(
        args.output,
        {
            "status": "GO" if passed else "NO_GO",
            "ppo_authorized": passed,
            "training_performed": False,
            "input_model_training_performed": bool(summary.get("training_performed")),
            "checks": checks,
            "input_hashes": {
                "protocol": protocol_hash,
                "frozen_protocol": sha256_file(args.frozen_protocol),
                "model_summary": sha256_file(args.model_summary),
                "model": sha256_file(model_path),
                "ledger": ledger_hash,
                "cascade": sha256_file(args.cascade),
                "risk": sha256_file(args.risk),
                "sequential_oracle": sequential_hash,
            },
            "provenance": experiment_provenance(args.config, experiment="evaluate_voi_gate"),
        },
    )
    print(f"VOI/PPO gate: {'GO' if passed else 'NO_GO'}")
    for check in checks:
        print(f"  [{'PASS' if check['passed'] else 'FAIL'}] {check['name']}: {check['actual']}")
    return 0 if passed or args.report_only else 2


if __name__ == "__main__":
    raise SystemExit(main())
