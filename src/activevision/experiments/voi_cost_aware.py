"""Screen exact-cost utility regression on development only; no calibration replay."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.inference import load_voi_policy
from activevision.decision.protocol import load_voi_protocol
from activevision.experiments.voi_utility_margin import select_margin


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol_v5.yaml"))
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new versioned experiment directory")
    design_path = Path("configs/voi_cost_aware_v1.json")
    design = json.loads(design_path.read_text())
    if (design["max_source_mean_harm"] != .1 or design["risk_delta"] != .05
            or design["harm_threshold_count"] != 102 or design["confirmation_permitted"] is not False):
        raise ValueError("experiment must preserve the frozen risk contract")
    policy = load_voi_policy(args.run / "model.joblib", args.run / "model_audit.json", args.run / "protocol.json")
    audit = json.loads((args.run / "model_audit.json").read_text())
    if sha256_file(args.ledger) != audit["input_sha256"]:
        raise ValueError("ledger hash mismatch")
    frozen = json.loads((args.run / "protocol.json").read_text())
    if sha256_file(args.protocol) != frozen["input_hashes"]["protocol"]:
        raise ValueError("protocol hash mismatch")
    cost_weight = load_voi_protocol(args.protocol).cost_weight
    # Persist the experiment specification before seeing development scores.
    from activevision.decision import cost_aware
    specification = {"design": design, "base_protocol_sha256": sha256_file(args.run / "protocol.json"),
        "ledger_sha256": sha256_file(args.ledger), "design_sha256": sha256_file(design_path),
        "implementation_sha256": sha256_file(Path(cost_aware.__file__)),
        "runner_sha256": sha256_file(Path(__file__)),
        "selection_sha256": sha256_file(Path(__file__).with_name("voi_utility_margin.py")),
        "cost_weight": cost_weight,
        "ranker_config": asdict(policy.estimator.config),
        "risk_sources_for_budget": len(set(policy.estimator.safety_calibration["risk_sources"])),
        "model_sha256": policy.model_hash}
    args.output.mkdir(parents=True)
    atomic_write_json(args.output / "protocol.json", specification)
    table = pd.read_csv(args.ledger, low_memory=False)
    development = table[(table.protocol_split == "development") &
                        (table.hardware_profile == frozen["gate_hardware_profile"])].copy()
    selection = select_margin(development, policy.estimator.config, design,
        risk_sources=len(set(policy.estimator.safety_calibration["risk_sources"])), cost_weight=cost_weight)
    baseline = select_margin(development, policy.estimator.config, design,
        risk_sources=len(set(policy.estimator.safety_calibration["risk_sources"])))
    chosen = next(r for r in selection["candidates"] if r["margin"] == selection["selected_margin"])
    baseline_chosen = next(r for r in baseline["candidates"] if r["margin"] == baseline["selected_margin"])
    useful = chosen["gain"] > max(0, baseline_chosen["gain"]) and chosen["action_rate"] > 0
    result = {"status": "DEVELOPMENT_CANDIDATE" if useful else "DEVELOPMENT_NO_GO",
        "selection": selection, "chosen": chosen, "cost_weight": cost_weight,
        "baseline_selection": baseline, "baseline_chosen": baseline_chosen,
        "gain_difference_vs_baseline": chosen["gain"] - baseline_chosen["gain"],
        "development_sources": int(development.sample_id.nunique()),
        "protocol_sha256": sha256_file(args.output / "protocol.json"),
        "calibration_outcomes_used": 0, "confirmation_rows_used": 0, "test_rows_used": 0,
        "deployment_authorized": False, "ppo_authorized": False,
        "interpretation": "corrective selection evidence, not independent performance or certification"}
    atomic_write_json(args.output / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
