"""Baselines A-E across every degradation axis (spec sections 5, 7.2, 7.5).

Two gaps this closes at once.

**Baselines B, C and D.** Spec section 5 lists seven baselines; only A, E, F
and G had been run. C in particular is the sanity floor: without it there is no
evidence any policy beats chance, which is the first question anyone asks.

**Every degradation axis.** Previous sweeps only ever ran ``blur``. The other
four are implemented and tested but were never evaluated, so any claim about
behaviour "under degradation" rested on a single axis. Section 7.5 is about
quality *regimes*, plural.

B, C and D run inside :class:`InspectionEnv`, so their cost, pixel accounting
and stopping rules are identical to the RL agent's by construction and cannot
flatter either side.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from activevision.baselines.cascade import run_cascade, stage_costs, tune_thresholds
from activevision.baselines.policies import (
    ConfidenceHeuristicPolicy,
    FixedResolutionPolicy,
    RandomPolicy,
    run_policy,
)
from activevision.aggregate import aggregate_seeds
from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.calibration import Calibration
from activevision.config import Config
from activevision.data.degrade import AXES
from activevision.data.mvtec import MVTecDataset
from activevision.data.splits import load_manifest
from activevision.metrics import evaluate
from activevision.models.classifier import BinaryClassifier, ClassifierRunner
from activevision.rl.config import load_rl_config
from activevision.rl.env import EnvConfig, InspectionEnv
from activevision.rl.inference import LocalPredictor
from activevision.seeding import set_seed
from activevision.vram import vram_report


def _env(
    manifest, predictor, env_config: EnvConfig, axis: str, severity: int
) -> InspectionEnv:
    """One env pinned to a specific degradation axis and severity."""
    variant = EnvConfig(
        max_steps=env_config.max_steps,
        base_resolution=env_config.base_resolution,
        resolution_levels=env_config.resolution_levels,
        zoom_levels=env_config.zoom_levels,
        min_crop_size=env_config.min_crop_size,
        degrade_axis=axis,
        degrade_severity=severity,
        reward=env_config.reward,
        tier_costs=env_config.tier_costs,
        initial_resolution=env_config.initial_resolution,
    )
    return InspectionEnv(manifest.test, predictor, variant)


def run_cell(
    config: Config,
    env_config: EnvConfig,
    category: str,
    axis: str,
    severity: int,
    runner: ClassifierRunner,
    calibration: Calibration,
    manifest,
    seed: int,
) -> list[dict[str, object]]:
    """Evaluate every non-RL baseline for one (category, axis, severity)."""
    rows: list[dict[str, object]] = []
    labels = np.array([s.label for s in manifest.test], dtype=np.int64)

    def record(method: str, report, cost: float, steps: float, pixels: float) -> None:
        rows.append(
            {
                "category": category,
                "seed": seed,
                "axis": axis,
                "severity": severity,
                "method": method,
                **report.as_dict(),
                "mean_cost": cost,
                "mean_steps": steps,
                "mean_pixel_fraction": pixels,
            }
        )

    # --- A: full image, one pass at base resolution --------------------------
    loader = DataLoader(
        MVTecDataset(
            manifest.test,
            image_size=config.image_size,
            degrade_axis=axis,
            degrade_severity=severity,
            seed=config.seed,
        ),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    _, prediction, _ = runner.predict_loader(loader)
    record(
        "A (full image)",
        evaluate(labels, prediction.prob, calibration=calibration),
        1.0,
        0.0,
        1.0,
    )

    # --- B, C, D: policies inside the environment ----------------------------
    cheapest = min(env_config.resolution_levels)
    predictor = LocalPredictor(runner, calibration=calibration)
    for policy in (
        FixedResolutionPolicy(resolution=cheapest),
        RandomPolicy(seed=config.seed),
        ConfidenceHeuristicPolicy(threshold=0.9),
    ):
        result = run_policy(
            _env(manifest, predictor, env_config, axis, severity), policy
        )
        record(
            policy.name,
            result.report,
            result.mean_cost,
            result.mean_steps,
            result.mean_pixel_fraction,
        )

    # --- E: tuned early-exit cascade -----------------------------------------
    resolutions = tuple(
        sorted(
            {config.image_size // 2, (config.image_size * 3) // 4, config.image_size}
        )
    )
    costs = stage_costs(resolutions, config.image_size)

    def stage_probs(samples) -> np.ndarray:
        columns = []
        for resolution in resolutions:
            stage_loader = DataLoader(
                MVTecDataset(
                    samples,
                    image_size=resolution,
                    degrade_axis=axis,
                    degrade_severity=severity,
                    seed=config.seed,
                ),
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=0,
            )
            columns.append(runner.predict_loader(stage_loader)[1].prob)
        return np.stack(columns, axis=1)

    val_probs = stage_probs(manifest.val)
    val_labels = np.array([s.label for s in manifest.val], dtype=np.int64)
    thresholds = tune_thresholds(
        val_probs,
        val_labels,
        costs,
        cost_weight=0.05,
        calibration=calibration,
    )
    cascade = run_cascade(
        stage_probs(manifest.test), thresholds, costs, calibration=calibration
    )
    record(
        "E (tuned cascade)",
        cascade.report(labels),
        cascade.mean_cost,
        float(np.mean(cascade.stage_used)),
        float("nan"),
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Baselines A-E across degradation axes"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/train_full_smallcnn.yaml")
    )
    parser.add_argument("--axes", nargs="+", default=list(AXES))
    parser.add_argument("--severities", nargs="+", type=int, default=None)
    args = parser.parse_args(argv)

    config, env_config, _ = load_rl_config(args.config)
    severities = args.severities or config.severities
    unknown = [a for a in args.axes if a not in AXES]
    if unknown:
        print(f"unknown axes {unknown}; expected any of {list(AXES)}")
        return 1

    categories = config.categories_on_disk()
    if not categories:
        print(f"no trained baselines in {config.output_dir}; run train_baseline first")
        return 1

    path = config.output_dir / "compare_baselines.csv"
    fingerprint_paths = [
        args.config,
        config.output_dir / "artifact_inventory.json",
        config.output_dir / "tier_costs.json",
    ]
    protocol_hash = hashlib.sha256(
        "|".join(
            sha256_file(path) for path in fingerprint_paths if path.is_file()
        ).encode("utf-8")
    ).hexdigest()
    if path.is_file():
        existing = pd.read_csv(path, keep_default_na=False)
        rows = (
            existing[existing.get("protocol_hash", "") == protocol_hash].to_dict(
                "records"
            )
            if "protocol_hash" in existing
            else []
        )
    else:
        rows: list[dict[str, object]] = []
    completed = {
        (int(row["seed"]), row["category"], row["axis"], int(row["severity"]))
        for row in rows
    }
    with vram_report("compare_baselines"):
        for seed, category in [(s, c) for s in config.seeds for c in categories]:
            set_seed(seed)
            manifest = load_manifest(config.manifest_path(category, seed))
            checkpoint = torch.load(
                config.checkpoint_path(category, seed),
                map_location="cpu",
                weights_only=True,
            )
            model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
            model.load_state_dict(checkpoint["state_dict"])
            runner = ClassifierRunner(model, device=config.device)
            runner.warmup(config.image_size, config.batch_size)

            for axis in args.axes:
                for severity in severities:
                    key = (seed, category, axis, severity)
                    if key in completed:
                        print(f"  SKIP completed {category} {axis} severity {severity}")
                        continue
                    calibration = Calibration.from_dict(
                        (checkpoint.get("calibration") or {}).get(str(severity))
                    )
                    cell = run_cell(
                        config,
                        env_config,
                        category,
                        axis,
                        severity,
                        runner,
                        calibration,
                        manifest,
                        seed,
                    )
                    for row in cell:
                        row["protocol_hash"] = protocol_hash
                    rows.extend(cell)
                    completed.add(key)
                    atomic_write_csv(path, pd.DataFrame.from_records(rows))
                    best = max(cell, key=lambda r: float(r["accuracy"]))
                    print(
                        f"  [{category:8s} {axis:11s} sev {severity}] "
                        f"best: {best['method']:26s} acc {best['accuracy']:.4f} "
                        f"@ cost {best['mean_cost']:.3f}"
                    )

    table = pd.DataFrame.from_records(rows)
    atomic_write_csv(path, table)
    atomic_write_json(
        config.output_dir / "compare_baselines_calibration_v1.json",
        {
            "decision_rule": "checkpoint calibration by severity",
            "seeds": config.seeds,
            "categories": categories,
            "protocol_hash": protocol_hash,
            "provenance": experiment_provenance(
                args.config, experiment="compare_baselines"
            ),
        },
    )

    print("\nmean accuracy and cost by method, averaged over all axes and severities:")
    summary = (
        table.groupby("method")[["accuracy", "macro_f1", "mean_cost", "mean_steps"]]
        .mean()
        .sort_values("accuracy", ascending=False)
    )
    print(summary.to_string())

    if len(config.seeds) > 1:
        spread = aggregate_seeds(table, keys=("method",))
        atomic_write_csv(config.output_dir / "compare_baselines_by_seed.csv", spread)
        print("\nacross seeds (method only):")
        print(spread.to_string(index=False))

    floor = (
        summary.loc["C (random)", "accuracy"] if "C (random)" in summary.index else None
    )
    if floor is not None:
        print(f"\nsanity floor (C, random): {floor:.4f}")
        beaten = summary[summary["accuracy"] > floor].index.tolist()
        print(f"methods above the floor: {beaten}")
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
