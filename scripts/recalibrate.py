"""Fit calibration onto already-trained checkpoints, without retraining.

Calibration is post-hoc: temperature and threshold are fitted on the validation
split from a frozen model's outputs. The weights do not move, so retraining to
obtain them would burn ~7 minutes per (category, seed) -- roughly 2.4 hours
across a five-seed run -- to reproduce weights that already exist on disk.

This script loads each checkpoint, fits one rule per severity on validation,
re-evaluates the test split under it, and rewrites both the checkpoint and
``baseline_a.csv``. Categories with no checkpoint are skipped, so it composes
with a partial run.

    py -3.14 scripts/recalibrate.py --config configs/mvtec.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from activevision.calibration import Calibration, fit_calibration  # noqa: E402
from activevision.config import load_config  # noqa: E402
from activevision.data.splits import load_manifest  # noqa: E402
from activevision.experiments.train_baseline import make_loader  # noqa: E402
from activevision.models.classifier import (  # noqa: E402
    BinaryClassifier,
    ClassifierRunner,
    evaluate_loader,
)
from activevision.seeding import set_seed  # noqa: E402
from activevision.vram import snapshot  # noqa: E402


def recalibrate_one(config, category: str, seed: int) -> list[dict[str, object]]:
    """Refit and re-evaluate one (category, seed). Returns the new CSV rows."""
    checkpoint_path = config.checkpoint_path(category, seed)
    manifest_path = config.manifest_path(category, seed)
    if not (checkpoint_path.is_file() and manifest_path.is_file()):
        return []

    set_seed(seed)
    manifest = load_manifest(manifest_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])

    print(f"\n=== {category} (seed {seed}) ===")
    rows: list[dict[str, object]] = []
    calibrations: dict[str, dict[str, float]] = {}
    for severity in config.severities:
        # Validation only. Fitting on test would leak the number being reported.
        val_labels, val_prediction, _ = ClassifierRunner(
            model, device=config.device
        ).predict_loader(make_loader(manifest.val, config, severity=severity))
        calibration = fit_calibration(val_labels, val_prediction.prob)
        calibrations[str(severity)] = calibration.to_dict()

        before, _ = evaluate_loader(
            model,
            make_loader(manifest.test, config, severity=severity),
            device=config.device,
        )
        after, seconds_per_image = evaluate_loader(
            model,
            make_loader(manifest.test, config, severity=severity),
            device=config.device,
            calibration=calibration,
        )
        rows.append(
            {
                "category": category,
                "seed": seed,
                "severity": severity,
                "degrade_axis": config.degrade_axis,
                **after.as_dict(),
                "weights_source": checkpoint.get("weights_source", "unknown"),
                "seconds_per_image": seconds_per_image,
                "calibration_temperature": calibration.temperature,
                "calibration_threshold": calibration.threshold,
                "accuracy_uncalibrated": before.accuracy,
                "macro_f1_uncalibrated": before.macro_f1,
                "ece_uncalibrated": before.ece,
                "vram_allocated_mb": snapshot().allocated_mb,
            }
        )
        print(
            f"  sev {severity}: acc {before.accuracy:.4f} -> {after.accuracy:.4f}   "
            f"f1 {before.macro_f1:.4f} -> {after.macro_f1:.4f}   "
            f"ece {before.ece:.4f} -> {after.ece:.4f}   "
            f"T {calibration.temperature:.2f} thr {calibration.threshold:.3f}"
        )

    checkpoint["calibration"] = calibrations
    torch.save(checkpoint, checkpoint_path)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    categories = config.categories or config.categories_on_disk()

    tables = [
        row
        for seed in config.seeds
        for category in categories
        for row in recalibrate_one(config, category, seed)
    ]
    if not tables:
        print("no checkpoints found; run train_baseline first")
        return 1

    results = pd.DataFrame.from_records(tables)
    path = config.output_dir / "baseline_a.csv"
    results.to_csv(path, index=False)
    print(f"\n{len(results)} rows written to {path}")

    delta_accuracy = (results["accuracy"] - results["accuracy_uncalibrated"]).mean()
    delta_ece = (results["ece"] - results["ece_uncalibrated"]).mean()
    print(f"mean accuracy change: {delta_accuracy:+.4f}")
    print(f"mean ECE change:      {delta_ece:+.4f}")
    identity = sum(
        1
        for _, r in results.iterrows()
        if Calibration(
            temperature=r["calibration_temperature"], threshold=r["calibration_threshold"]
        ).is_identity
    )
    print(f"cells left at the identity rule: {identity} of {len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
