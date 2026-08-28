"""Freeze the validated pre-training protocol and its evidence in one file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.config import load_config


def _read_json(path: Path, *, required: bool = True) -> dict:
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec_hard.yaml"))
    parser.add_argument("--categories", nargs="+", default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    output = config.output_dir
    categories = args.categories or config.categories
    required = {
        "tier_costs": output / "tier_costs.json",
        "restoration_divergence": output / "restoration_divergence_diffusion.json",
        "cascade": output / "cascade_calibration_v1.json",
        "baseline_comparison": output / "compare_baselines_calibration_v1.json",
    }
    evidence = {name: _read_json(path) for name, path in required.items()}

    policies: dict[str, dict] = {}
    eligible: list[str] = []
    excluded: list[str] = []
    for category in categories:
        path = output / f"ppo_best_params_{category}.json"
        policy = _read_json(path)
        policies[category] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "selection": policy,
        }
        (eligible if policy.get("learning_gate") is True else excluded).append(category)

    frozen = {
        "status": "ready" if eligible else "blocked_no_sustained_learning",
        "rule": "Pareto sweeps may run only for categories passing learning_gate.",
        "eligible_categories": eligible,
        "excluded_categories": excluded,
        "policies": policies,
        "evidence": evidence,
        "evidence_hashes": {
            name: sha256_file(path) for name, path in required.items()
        },
        "provenance": experiment_provenance(args.config, experiment="freeze_protocol"),
    }
    destination = output / "pretraining_protocol_v1.json"
    atomic_write_json(destination, frozen)
    print(f"frozen protocol: {destination}")
    print(f"eligible categories: {eligible or 'none'}")
    print(f"excluded categories: {excluded or 'none'}")
    return 0 if eligible else 2


if __name__ == "__main__":
    raise SystemExit(main())
