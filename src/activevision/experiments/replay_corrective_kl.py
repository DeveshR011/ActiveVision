"""Verify the live demo adapter reproduces every saved calibration decision."""

import argparse
import json
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.corrective_kl import load_corrective_kl_policy
from activevision.decision.inference import load_voi_policy
from activevision.decision.model import NUMERIC_FEATURES, STATE_COLUMNS
from activevision.decision.ranking import TRANSFER_CATEGORICAL_FEATURES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "experiment", "ledger", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("replay output must be new")
    spec = json.loads((args.experiment / "protocol.json").read_text())
    if sha256_file(args.ledger) != spec["ledger_sha256"]:
        raise ValueError("replay ledger mismatch")
    base = load_voi_policy(args.run / "model.joblib", args.run / "model_audit.json", args.run / "protocol.json")
    policy = load_corrective_kl_policy(base, args.experiment)
    frozen = json.loads((args.run / "protocol.json").read_text())
    rows = pd.read_csv(args.ledger, low_memory=False)
    rows = rows[(rows.protocol_split == "calibration") &
        rows.sample_id.isin(base.estimator.safety_calibration["risk_sources"]) &
        (rows.hardware_profile == frozen["gate_hardware_profile"])]
    expected = pd.read_csv(args.experiment / "decisions.csv").set_index(list(STATE_COLUMNS))
    fields = list(dict.fromkeys([*STATE_COLUMNS, *TRANSFER_CATEGORICAL_FEATURES, *NUMERIC_FEATURES, "affordable"]))
    action_mix, count = {}, 0
    for state, table in rows.groupby(list(STATE_COLUMNS), sort=False):
        # Only the frozen pre-action schema reaches live inference.
        decision = policy.decide(table[fields])
        if decision["action_key"] != expected.loc[state, "action_key"]:
            raise ValueError(f"live/offline decision mismatch: {state}")
        action_mix[decision["action_kind"]] = action_mix.get(decision["action_kind"], 0) + 1
        count += 1
    if count != len(expected) or count == 0:
        raise ValueError("incomplete replay population")
    report = {"status": "ALL_DECISIONS_MATCH", "states": count, "action_mix": action_mix,
        "experiment_sha256": sha256_file(args.experiment / "result.json"),
        "confirmation_rows_used": 0, "deployment_authorized": False, "ppo_authorized": False}
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
