"""Verify completed expansion, freeze a new protocol, audit and optionally refit VOI."""

import argparse
import json
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.readiness_v5 import audit_v5_table
from activevision.experiments.expand_calibration import verify_plan
from activevision.experiments import freeze_voi_protocol_v5, train_voi_v5
from activevision.experiments.run_liveness import run_heartbeat


def verify_completed(plan_path):
    plan = verify_plan(plan_path)
    directory = plan_path.parent
    plan_hash = sha256_file(plan_path)
    status = json.loads((directory / "status.json").read_text())
    ledger_path = directory / "unified_action_ledger.csv"
    if (status.get("status") != "EXPANDED_LEDGER_READY_FOR_NEW_PROTOCOL_FREEZE" or
            status.get("plan_sha256") != plan_hash or
            status.get("ledger_sha256") != sha256_file(ledger_path)):
        raise ValueError("expansion completion receipt mismatch")
    from activevision.config import load_config
    config = load_config(Path(plan["config"]))
    frames, hashes = [], {}
    for category, splits in plan["categories"].items():
        checkpoint = directory / f"baseline_{category}_s0.pt"
        digest = sha256_file(checkpoint)
        marker = json.loads(checkpoint.with_suffix(".json").read_text())
        if marker.get("checkpoint_sha256") != digest or marker.get("plan_sha256") != plan_hash:
            raise ValueError("classifier checkpoint binding mismatch")
        hashes[checkpoint.name] = digest
        source_hashes = {row["source_sha256"] for row in splits["calibration"]}
        for severity in config.severities:
            block = directory / f"outcomes_{category}_sev{severity}.csv"
            block_hash = sha256_file(block)
            marker = json.loads(block.with_suffix(".json").read_text())
            if (marker.get("checkpoint_sha256") != digest or marker.get("plan_sha256") != plan_hash or
                    marker.get("csv_sha256") != block_hash):
                raise ValueError("outcome block binding mismatch")
            table = pd.read_csv(block)
            if (set(table.source_sha256) != source_hashes or set(table.category) != {category} or
                    set(table.severity) != {severity} or set(table.protocol_split) != {"calibration"}):
                raise ValueError("outcome population differs from reservation")
            frames.append(table)
            hashes[block.name] = block_hash
    old = pd.read_csv(plan["predecessor_ledger"])
    old["source_sha256"] = old.sample_path.map({path: sha256_file(Path(path)) for path in old.sample_path.unique()})
    expected = pd.concat([old, *frames], ignore_index=True)
    actual = pd.read_csv(ledger_path)
    assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
    audit = audit_v5_table(actual)
    new_sources = pd.concat(frames).source_sha256.nunique()
    if new_sources != plan["new_calibration_sources"]:
        raise ValueError("new-source count differs from plan")
    return plan, {"status": "EXPANSION_INDEPENDENTLY_VERIFIED", "plan_sha256": plan_hash,
        "ledger_sha256": sha256_file(ledger_path), "new_calibration_sources": int(new_sources),
        "audit": audit, "artifact_hashes": hashes,
        "confirmation_evaluated": False, "publication_claim_authorized": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exposure-record", type=Path, required=True)
    parser.add_argument("--predecessor", type=Path, default=Path("outputs/mvtec/voi_protocol_v4.json"))
    parser.add_argument("--calibration-design", type=Path, default=Path("configs/voi_calibration_design_v1.json"))
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new versioned output directory")
    args.output.mkdir(parents=True)
    stage = "verify"
    with run_heartbeat(args.output):
        try:
            atomic_write_json(args.output / "status.json", {"status": "RUNNING", "stage": stage})
            plan, report = verify_completed(args.plan)
            atomic_write_json(args.output / "verification.json", report)
            stage = "freeze"
            atomic_write_json(args.output / "status.json", {"status": "RUNNING", "stage": stage})
            frozen = args.output / "protocol.json"
            ledger = args.plan.parent / "unified_action_ledger.csv"
            common = ["--config", plan["config"], "--protocol", plan["protocol"]]
            freeze_voi_protocol_v5.main(common + ["--ledger", str(ledger), "--predecessor", str(args.predecessor),
                "--confirmation-manifest", plan["confirmation"], "--exposure-record", str(args.exposure_record),
                "--calibration-design", str(args.calibration_design), "--output", str(frozen)])
            training = common + ["--input", str(ledger), "--frozen-protocol", str(frozen)]
            stage = "audit"
            atomic_write_json(args.output / "status.json", {"status": "RUNNING", "stage": stage})
            train_voi_v5.main(training + ["--output", str(args.output / "readiness.json")])
            if args.fit:
                stage = "fit"
                atomic_write_json(args.output / "status.json", {"status": "RUNNING", "stage": stage})
                train_voi_v5.main(training + ["--fit", "--authorize-training", "--output", str(args.output / "model_audit.json"),
                    "--model-output", str(args.output / "model.joblib")])
            result = {"status": "FITTED_CONFIRMATION_PENDING" if args.fit else "AUDITED_NOT_FITTED",
                      "ppo_authorized": False, "deployment_authorized": False, "confirmation_evaluated": False}
            if args.fit:
                audit = json.loads((args.output / "model_audit.json").read_text())
                calibration = audit["metrics"]["safety_calibration"]
                result["calibration_result"] = {key: calibration[key] for key in
                    ("threshold", "action_rate", "gain_over_stop", "harmful_rate_upper_bound")}
                result["useful_actions_on_calibration"] = calibration["action_rate"] > 0 and calibration["gain_over_stop"] > 0
            atomic_write_json(args.output / "status.json", result)
        except Exception as error:
            atomic_write_json(args.output / "status.json", {"status": "FAILED", "stage": stage, "error": str(error)})
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
