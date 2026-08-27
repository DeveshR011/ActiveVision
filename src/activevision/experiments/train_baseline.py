"""Baseline A: full-image inference, no adaptivity (spec section 5.A / 6.2).

Trains one classifier per category on clean images, then evaluates it at every
configured degradation severity. Measured per-image latency is recorded here
because it is the denominator for every matched-compute comparison later -- it
is measured, not assumed.

The final clean-severity accuracy seeds the section 11.4 regression guard.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from activevision.aggregate import aggregate_seeds
from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
)
from activevision.calibration import fit_calibration
from activevision.config import Config, load_config
from activevision.data.mvtec import MVTecDataset, list_categories
from activevision.data.splits import SplitManifest, build_splits, save_manifest
from activevision.models.classifier import (
    BinaryClassifier,
    ClassifierRunner,
    evaluate_loader,
    train_classifier,
)
from activevision.seeding import set_seed
from activevision.vram import snapshot, vram_report


def make_loader(
    samples: list,
    config: Config,
    severity: int = 0,
    shuffle: bool = False,
    augment: bool = False,
    seed: int | None = None,
) -> DataLoader:
    """Build a DataLoader over one split at one degradation severity.

    ``augment`` enables scale/flip augmentation and belongs on the training
    split only. It is what makes the agent's crop actions in-distribution;
    without it a crop is a zoom level the classifier has never seen.
    """
    dataset = MVTecDataset(
        samples,
        image_size=config.image_size,
        degrade_axis=config.degrade_axis,
        degrade_severity=severity,
        seed=config.seed if seed is None else seed,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=config.device == "cuda",
        drop_last=False,
    )


def class_weights(manifest: SplitManifest) -> torch.Tensor:
    """Inverse-frequency weights, so a skewed split does not collapse to one class."""
    labels = [s.label for s in manifest.train]
    counts = [max(1, labels.count(0)), max(1, labels.count(1))]
    total = sum(counts)
    return torch.tensor([total / (2 * c) for c in counts], dtype=torch.float32)


def train_one_category(
    config: Config, category: str, seed: int
) -> tuple[BinaryClassifier, pd.DataFrame, dict[str, dict[str, float]]]:
    """Train Baseline A for one category at one seed.

    The seed drives the split as well as initialisation, so each seed gets
    its own manifest. Reusing one split across seeds would produce error
    bars that capture optimiser noise only, hiding the larger variance from
    which images land in test.
    """
    set_seed(seed)
    manifest = build_splits(
        config.dataset_root,
        category,
        seed=seed,
        ratios=config.split_ratios,
        n_synthetic_positives=config.n_synthetic_positives,
        cache_dir=(
            config.cache_dir_for_seed(seed)
            if config.n_synthetic_positives > 0
            else None
        ),
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest, config.manifest_path(category, seed))

    counts = manifest.counts()
    print(
        f"\n=== {category} (seed {seed}) === splits {counts} "
        f"(+{sum(1 for s in manifest.train if s.synthetic)} synthetic positives)"
    )

    model = BinaryClassifier(
        config.backbone,
        pretrained=config.pretrained,
        allow_random_fallback=config.allow_random_fallback,
    )
    if model.weights_source != "pretrained":
        print(
            f"  WARNING: backbone weights are {model.weights_source!r}, not pretrained"
        )
    with vram_report(f"train[{category}]"):
        train_classifier(
            model,
            make_loader(
                manifest.train,
                config,
                severity=0,
                shuffle=True,
                augment=True,
                seed=seed,
            ),
            make_loader(manifest.val, config, severity=0, seed=seed),
            epochs=config.epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            device=config.device,
            class_weights=class_weights(manifest),
            # Cascade stages and the agent's SET_RESOLUTION actions feed sizes
            # below image_size; without training on them they are OOD.
            resolution_choices=tuple(
                sorted(
                    {
                        config.image_size,
                        config.image_size // 2,
                        (config.image_size * 3) // 4,
                    }
                )
            ),
        )

    rows: list[dict[str, object]] = []
    calibrations: dict[str, dict[str, float]] = {}
    for severity in config.severities:
        # Fit on VALIDATION, never on test. One rule per severity, because the
        # model's overconfidence under heavy blur differs from its behaviour on
        # clean images -- and severity is where the headroom lives.
        val_labels, val_prediction, _ = ClassifierRunner(
            model, device=config.device
        ).predict_loader(
            make_loader(manifest.val, config, severity=severity, seed=seed)
        )
        calibration = fit_calibration(val_labels, val_prediction.prob)
        calibrations[str(severity)] = calibration.to_dict()

        report, seconds_per_image = evaluate_loader(
            model,
            make_loader(manifest.test, config, severity=severity, seed=seed),
            device=config.device,
            calibration=calibration,
        )
        rows.append(
            {
                "category": category,
                "seed": seed,
                "severity": severity,
                "degrade_axis": config.degrade_axis,
                **report.as_dict(),
                "weights_source": model.weights_source,
                "seconds_per_image": seconds_per_image,
                "calibration_temperature": calibration.temperature,
                "calibration_threshold": calibration.threshold,
                "vram_allocated_mb": snapshot().allocated_mb,
            }
        )
        print(
            f"  severity {severity}: acc {report.accuracy:.4f}  f1 {report.macro_f1:.4f}  "
            f"auroc {report.auroc:.4f}  ece {report.ece:.4f}  "
            f"T {calibration.temperature:.2f} thr {calibration.threshold:.3f}  "
            f"{seconds_per_image * 1000:.2f} ms/img"
        )
    return model, pd.DataFrame.from_records(rows), calibrations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baseline A: full-image inference")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/step1_oracle.yaml")
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    categories = config.categories or list_categories(config.dataset_root)
    if not categories:
        print(f"no categories found under {config.dataset_root}")
        return 1

    config.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"seeds: {config.seeds}")
    tables: list[pd.DataFrame] = []
    for seed in config.seeds:
        for category in categories:
            model, table, calibrations = train_one_category(config, category, seed)
            tables.append(table)
            checkpoint_path = config.checkpoint_path(category, seed)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "backbone": config.backbone,
                    "seed": seed,
                    "weights_source": model.weights_source,
                    # Stored beside the weights so every downstream stage loads
                    # the same decision rule rather than re-deriving one. Two
                    # stages disagreeing about what "correct" means is the
                    # failure this prevents.
                    "calibration": calibrations,
                },
                checkpoint_path,
            )
            atomic_write_json(
                checkpoint_path.with_suffix(".provenance.json"),
                experiment_provenance(
                    config.source_path,
                    manifest_path=config.manifest_path(category, seed),
                    checkpoint_path=checkpoint_path,
                    experiment="train_baseline",
                ),
            )

    results = pd.concat(tables, ignore_index=True)
    atomic_write_csv(config.output_dir / "baseline_a.csv", results)

    # Seed the section 11.4 regression guard, per seed. A reference holding one
    # seed would let the other four drift undetected.
    clean = results[results["severity"] == 0]
    guard = {
        str(seed): {
            str(row["category"]): float(row["accuracy"]) for _, row in group.iterrows()
        }
        for seed, group in clean.groupby("seed")
    }
    if guard:
        atomic_write_json(
            config.output_dir / "baseline_a_reference.json",
            {
                "backbone": config.backbone,
                "image_size": config.image_size,
                "accuracy_by_seed": guard,
                "provenance": experiment_provenance(
                    config.source_path, experiment="baseline_a"
                ),
            },
        )

    # Report mean +/- std across seeds when there is more than one.
    if len(config.seeds) > 1:
        summary = aggregate_seeds(results, keys=("category", "severity"))
        print("\nacross seeds:")
        print(summary.to_string(index=False))
        atomic_write_csv(config.output_dir / "baseline_a_by_seed.csv", summary)

    print(f"\nresults written to {config.output_dir / 'baseline_a.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
