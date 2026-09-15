"""Wire supplied confirmation evidence through preparation, freeze, audit and optional fit."""

import argparse
from pathlib import Path

from activevision.artifacts import atomic_write_json
from activevision.experiments import freeze_voi_protocol_v5, prepare_confirmation_v5, train_voi_v5


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--acquisition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ledger", default="outputs/mvtec/unified_action_ledger.csv")
    parser.add_argument("--predecessor", default="outputs/mvtec/voi_protocol_v4.json")
    parser.add_argument("--config", default="configs/mvtec.yaml")
    parser.add_argument("--protocol", default="configs/voi_protocol_v5.yaml")
    parser.add_argument("--calibration-design", default="configs/voi_calibration_design_v1.json")
    parser.add_argument("--fit", action="store_true", help="explicitly authorize VOI fitting after audit; never PPO")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new versioned run directory")
    args.output.mkdir(parents=True)
    stage = "prepare"
    prepared = args.output / "population"
    frozen = args.output / "protocol.json"
    common = ["--config", args.config, "--protocol", args.protocol]
    try:
        prepare_confirmation_v5.main(["--inventory", str(args.inventory), "--acquisition", str(args.acquisition),
                                      "--output", str(prepared)])
        stage = "freeze"
        freeze_voi_protocol_v5.main(common + ["--ledger", args.ledger, "--predecessor", args.predecessor,
            "--calibration-design", args.calibration_design,
            "--confirmation-manifest", str(prepared / "manifest.csv"),
            "--exposure-record", str(prepared / "exposure.json"), "--output", str(frozen)])
        training = common + ["--input", args.ledger, "--frozen-protocol", str(frozen)]
        stage = "audit"
        train_voi_v5.main(training + ["--output", str(args.output / "readiness.json")])
        if args.fit:
            stage = "fit"
            train_voi_v5.main(training + ["--fit", "--authorize-training",
                "--output", str(args.output / "model_audit.json"),
                "--model-output", str(args.output / "model.joblib")])
    except Exception as error:
        atomic_write_json(args.output / "status.json", {"status": "BLOCKED", "stage": stage,
            "error": str(error), "ppo_authorized": False, "deployment_authorized": False})
        raise
    atomic_write_json(args.output / "status.json", {
        "status": "FITTED_CONFIRMATION_PENDING" if args.fit else "AUDITED_NOT_FITTED",
        "training_performed": args.fit, "ppo_authorized": False, "deployment_authorized": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
