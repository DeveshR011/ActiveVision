"""Run a v5 inspection demonstration from an image with existing model artifacts."""

import argparse
import json
from pathlib import Path

import cv2
import torch
from PIL import Image

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.calibration import Calibration
from activevision.data.mvtec import load_image
from activevision.decision.image_controller import inspect_image
from activevision.decision.inference import load_voi_policy
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.ranking import RankedVOIEstimator
from activevision.models.classifier import BinaryClassifier, ClassifierRunner
from activevision.rl.config import load_rl_config
from activevision.rl.inference import BatchedPredictor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "checkpoint", "model", "summary", "frozen-protocol", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol_v5.yaml"))
    parser.add_argument("--category", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--severity", type=int, default=0,
                        help="Known input severity; selects calibration, does not synthetically degrade the image")
    parser.add_argument("--hardware-profile", choices=["resident", "swapped"], default="resident")
    parser.add_argument("--corrective-kl-experiment", type=Path,
                        help="Opt-in corrective research demo only; grants no deployment or confirmation authority")
    args = parser.parse_args(argv)
    if args.seed < 0 or not 0 <= args.severity <= 5:
        parser.error("invalid seed or severity")
    # A fresh output directory avoids accidentally replacing an image/model artifact.
    if args.output.exists():
        raise FileExistsError("inspection output must be a new directory")
    policy = load_voi_policy(args.model, args.summary, args.frozen_protocol)
    if not isinstance(policy.estimator, RankedVOIEstimator):
        raise ValueError("image demonstration requires a v5 model")
    if args.corrective_kl_experiment:
        from activevision.decision.corrective_kl import load_corrective_kl_policy
        policy = load_corrective_kl_policy(policy, args.corrective_kl_experiment)
    frozen = json.loads(args.frozen_protocol.read_text(encoding="utf-8"))
    if frozen["input_hashes"].get("protocol") != sha256_file(args.protocol):
        raise ValueError("protocol does not match the frozen model")
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if summary.get("provenance", {}).get("config_sha256") != sha256_file(args.config):
        raise ValueError("image configuration does not match model training provenance")
    config, env, _ = load_rl_config(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if str(args.severity) not in checkpoint.get("calibration", {}):
        raise ValueError("checkpoint lacks exact input-severity calibration")
    model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    predictor = BatchedPredictor(ClassifierRunner(model, device=config.device), max_batch=config.batch_size,
        calibration=Calibration.from_dict(checkpoint["calibration"][str(args.severity)]))
    result, view = inspect_image(load_image(args.image), predictor, policy, env,
        load_voi_protocol(args.protocol), category=args.category, seed=args.seed,
        severity=args.severity, hardware_profile=args.hardware_profile)
    args.output.mkdir(parents=True)
    resolution = result["resolution"]
    Image.fromarray(cv2.resize(view, (resolution, resolution), interpolation=cv2.INTER_AREA)).save(args.output / "selected_view.png")
    result["input_hashes"] = {name: sha256_file(getattr(args, name))
                             for name in ("image", "checkpoint", "model", "summary", "config", "protocol", "frozen_protocol")}
    result["selected_view"] = str((args.output / "selected_view.png").resolve())
    atomic_write_json(args.output / "decision.json", result)
    print(f"Inspected image: {result['action_key']}; report: {args.output / 'decision.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
