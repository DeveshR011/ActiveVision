"""Baseline E: tuned early-exit cascade (spec sections 5 and 7.2).

Comparing E against G is what tells you whether RL beats a well-tuned non-RL
heuristic. Spec section 5 is explicit that this number has to exist in the
writeup even if it is not flattering, so this script produces the cascade's
whole accuracy/compute curve rather than one operating point.

Thresholds are fitted on the validation split and evaluated on test. Tuning on
test would make the cascade look better than it is and quietly hand the RL
agent an unfair win.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from activevision.baselines.cascade import (
    pareto_frontier,
    run_cascade,
    stage_costs,
    tune_thresholds,
)
from activevision.aggregate import aggregate_seeds
from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.calibration import Calibration
from activevision.config import Config, load_config
from activevision.data.mvtec import MVTecDataset
from activevision.data.splits import Sample, load_manifest
from activevision.models.classifier import BinaryClassifier, ClassifierRunner
from activevision.seeding import set_seed
from activevision.vram import vram_report

DEFAULT_RESOLUTIONS = (64, 96, 128)


def stage_probabilities(
    runner: ClassifierRunner,
    samples: list[Sample],
    config: Config,
    resolutions: tuple[int, ...],
    severity: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(stage_probs, labels)`` by running every stage once.

    Each stage is one full pass at one resolution. Caching them here turns
    threshold tuning into a numpy grid search instead of thousands of GPU
    passes.
    """
    columns: list[np.ndarray] = []
    labels = np.array([s.label for s in samples], dtype=np.int64)
    for resolution in resolutions:
        loader = DataLoader(
            MVTecDataset(
                samples,
                image_size=resolution,
                degrade_axis=config.degrade_axis,
                degrade_severity=severity,
                seed=config.seed,
            ),
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )
        _, prediction, _ = runner.predict_loader(loader)
        columns.append(prediction.prob)
    return np.stack(columns, axis=1), labels


def run_category(
    config: Config, category: str, resolutions: tuple[int, ...], seed: int
) -> pd.DataFrame:
    """Tune the cascade on validation and score it on test, per severity."""
    set_seed(seed)
    manifest = load_manifest(config.manifest_path(category, seed))

    checkpoint = torch.load(
        config.checkpoint_path(category, seed), map_location="cpu", weights_only=True
    )
    model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    runner = ClassifierRunner(model, device=config.device)
    runner.warmup(config.image_size, config.batch_size)

    costs = stage_costs(resolutions, config.image_size)
    rows: list[dict[str, object]] = []

    for severity in config.severities:
        calibration = Calibration.from_dict(
            (checkpoint.get("calibration") or {}).get(str(severity))
        )
        val_probs, val_labels = stage_probabilities(
            runner, manifest.val, config, resolutions, severity
        )
        test_probs, test_labels = stage_probabilities(
            runner, manifest.test, config, resolutions, severity
        )

        # The headline operating point, tuned at the same cost_weight the RL
        # agent is trained with so the two are answering the same question.
        thresholds = tune_thresholds(
            val_probs,
            val_labels,
            costs,
            cost_weight=0.05,
            calibration=calibration,
        )
        result = run_cascade(test_probs, thresholds, costs, calibration=calibration)
        report = result.report(test_labels)
        rows.append(
            {
                "category": category,
                "seed": seed,
                "severity": severity,
                "kind": "operating_point",
                "cost_weight": 0.05,
                "thresholds": list(thresholds),
                "resolutions": list(resolutions),
                **report.as_dict(),
                "mean_cost": result.mean_cost,
                "exit_rates": list(result.exit_rates),
                "weights_source": checkpoint.get("weights_source", "unknown"),
            }
        )
        print(
            f"  [{category} sev {severity}] cascade acc {report.accuracy:.4f}  "
            f"cost {result.mean_cost:.3f}  thresholds {thresholds}  "
            f"exits {[f'{r:.2f}' for r in result.exit_rates]}"
        )

        # The whole curve, tuned on validation and reported on test.
        for point in pareto_frontier(
            val_probs, val_labels, costs, calibration=calibration
        ):
            tuned = tuple(point["thresholds"])
            test_result = run_cascade(test_probs, tuned, costs, calibration=calibration)
            test_report = test_result.report(test_labels)
            rows.append(
                {
                    "category": category,
                    "seed": seed,
                    "severity": severity,
                    "kind": "pareto",
                    "cost_weight": point["cost_weight"],
                    "thresholds": list(tuned),
                    "resolutions": list(resolutions),
                    **test_report.as_dict(),
                    "mean_cost": test_result.mean_cost,
                    "exit_rates": list(test_result.exit_rates),
                    "weights_source": checkpoint.get("weights_source", "unknown"),
                }
            )
    return pd.DataFrame.from_records(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baseline E: tuned early-exit cascade")
    parser.add_argument("--config", type=Path, default=Path("configs/train_full.yaml"))
    parser.add_argument("--resolutions", nargs="+", type=int, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    cascade_section = config.extra.get("cascade", {}) or {}
    resolutions = tuple(
        args.resolutions or cascade_section.get("resolutions", DEFAULT_RESOLUTIONS)
    )
    if sorted(resolutions) != list(resolutions):
        print(f"resolutions must ascend (cheapest stage first), got {resolutions}")
        return 1

    categories = config.categories or config.categories_on_disk()
    categories = [
        c for c in categories if config.checkpoint_path(c, config.seeds[0]).is_file()
    ]
    if not categories:
        print(f"no trained baselines in {config.output_dir}; run train_baseline first")
        return 1

    print(
        f"cascade stages: {resolutions} (costs {stage_costs(resolutions, config.image_size)})"
    )
    path = config.output_dir / "cascade_baseline.csv"
    artifact_hashes = [
        {
            "category": category,
            "seed": seed,
            "manifest": sha256_file(config.manifest_path(category, seed)),
            "checkpoint": sha256_file(config.checkpoint_path(category, seed)),
        }
        for seed in config.seeds
        for category in categories
    ]
    protocol_hash = hashlib.sha256(
        json.dumps(
            {
                "config": args.config.read_text(encoding="utf-8"),
                "resolutions": resolutions,
                "artifacts": artifact_hashes,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if path.is_file():
        existing = pd.read_csv(path, keep_default_na=False)
        frames = (
            [existing[existing["protocol_hash"] == protocol_hash]]
            if "protocol_hash" in existing
            else []
        )
    else:
        frames: list[pd.DataFrame] = []
    completed = {
        (str(row.category), int(row.seed))
        for frame in frames
        for row in frame[["category", "seed"]].drop_duplicates().itertuples()
    }
    with vram_report("cascade"):
        for seed in config.seeds:
            for category in categories:
                if (category, seed) in completed:
                    print(f"  SKIP completed {category} seed {seed}")
                    continue
                frame = run_category(config, category, resolutions, seed)
                frame["protocol_hash"] = protocol_hash
                frames.append(frame)
                completed.add((category, seed))
                atomic_write_csv(path, pd.concat(frames, ignore_index=True))

    results = pd.concat(frames, ignore_index=True)
    atomic_write_csv(path, results)

    operating = results[results["kind"] == "operating_point"]
    summary = {
        "resolutions": list(resolutions),
        "mean_accuracy": float(operating["accuracy"].mean()),
        "mean_cost": float(operating["mean_cost"].mean()),
    }
    summary["protocol_hash"] = protocol_hash
    atomic_write_json(config.output_dir / "cascade_summary.json", summary)
    atomic_write_json(
        config.output_dir / "cascade_calibration_v1.json",
        {
            "decision_rule": "checkpoint calibration by severity",
            "seeds": config.seeds,
            "categories": categories,
            "protocol_hash": protocol_hash,
            "provenance": experiment_provenance(
                args.config, experiment="cascade_baseline"
            ),
        },
    )

    if len(config.seeds) > 1:
        spread = aggregate_seeds(operating, keys=("category", "severity"))
        print("\nacross seeds:")
        print(spread.to_string(index=False))
    else:
        print(
            "\n"
            + operating[
                ["category", "severity", "accuracy", "macro_f1", "mean_cost"]
            ].to_string(index=False)
        )
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
