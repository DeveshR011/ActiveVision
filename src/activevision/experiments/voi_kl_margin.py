"""Versioned corrective KL calibration; no test, confirmation or PPO access."""

import argparse
import json
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
from activevision.decision.inference import load_voi_policy
from activevision.decision.kl_risk import kl_upper
from activevision.decision.ranking import choose_actions
from activevision.experiments.diagnose_voi_thresholds import diagnose
from activevision.experiments.voi_utility_margin import select_margin


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new versioned output directory")
    design_path = Path("configs/voi_kl_margin_v1.json")
    design = json.loads(design_path.read_text())
    if (design["max_source_mean_harm"] != .1 or design["risk_delta"] != .05
            or design["harm_threshold_count"] != 102 or design["confirmation_permitted"] is not False):
        raise ValueError("unchanged 10% risk and 95% confidence contract required")
    policy = load_voi_policy(args.run / "model.joblib", args.run / "model_audit.json", args.run / "protocol.json")
    frozen = json.loads((args.run / "protocol.json").read_text())
    if sha256_file(args.ledger) != frozen["input_hashes"]["unified_ledger"]:
        raise ValueError("ledger hash mismatch")
    from activevision.decision import kl_risk
    specification = {"design": design, "model_sha256": policy.model_hash,
        "base_protocol_sha256": policy.protocol_hash, "ledger_sha256": sha256_file(args.ledger),
        "implementation_sha256": sha256_file(Path(kl_risk.__file__)),
        "runner_sha256": sha256_file(Path(__file__)),
        "selection_sha256": sha256_file(Path(__file__).with_name("voi_utility_margin.py")),
        "confirmation_authorized": False, "publication_claim_authorized": False}
    args.output.mkdir(parents=True)
    atomic_write_json(args.output / "protocol.json", specification)
    table = pd.read_csv(args.ledger, low_memory=False)
    table = table[table.hardware_profile == frozen["gate_hardware_profile"]]
    development = table[table.protocol_split == "development"].copy()
    risk_sources = set(policy.estimator.safety_calibration["risk_sources"])
    if risk_sources & set(development.sample_id):
        raise ValueError("development/risk source overlap")
    selection = select_margin(development, policy.estimator.config, design, risk_sources=len(risk_sources))
    # Lock the development-only margin before reading calibration outcomes.
    atomic_write_json(args.output / "selection.json", selection)
    calibration = table[(table.protocol_split == "calibration") & table.sample_id.isin(risk_sources)].reset_index(drop=True)
    if set(calibration.sample_id) != risk_sources:
        raise ValueError("risk population mismatch")
    scores = policy.estimator.predict(calibration) - selection["selected_margin"]
    harm = policy.estimator.predict_harm(calibration)
    result = diagnose(calibration, scores, harm)
    for row in result["thresholds"]:
        row["hoeffding_upper_bound"] = row["harm_upper_bound"]
        row["harm_upper_bound"] = (0. if row["threshold"] == -1 else
            kl_upper(row["observed_source_mean_harm"], len(risk_sources)))
        row["confidence_bound_rejected"] = row["harm_upper_bound"] > .1
    feasible = [r for r in result["thresholds"] if not r["confidence_bound_rejected"]]
    chosen = max(feasible, key=lambda r: (r["gain_over_stop"], -r["harm_upper_bound"], -r["threshold"]))
    selected = choose_actions(calibration, scores, harm, chosen["threshold"])
    atomic_write_csv(args.output / "decisions.csv", selected)
    result.update({"status": "CORRECTIVE_USEFUL_NON_STOP" if chosen["action_rate"] > 0 and chosen["gain_over_stop"] > 0 else "NO_GO",
        "chosen": chosen, "margin": selection["selected_margin"], "selection": selection,
        "bound_method": "source_mean_chernoff_kl_fixed_grid_union_bound",
        "protocol_sha256": sha256_file(args.output / "protocol.json"),
        "selection_sha256": sha256_file(args.output / "selection.json"),
        "decisions_sha256": sha256_file(args.output / "decisions.csv"),
        "confirmation_rows_used": 0, "test_rows_used": 0,
        "fresh_certification": False, "publication_claim_authorized": False,
        "deployment_authorized": False, "ppo_authorized": False})
    atomic_write_json(args.output / "result.json", result)
    print(json.dumps({"status": result["status"], "margin": result["margin"], "chosen": chosen}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
