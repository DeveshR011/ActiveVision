"""Regenerate deterministic manifests and seed-isolated CutPaste caches only."""

from __future__ import annotations

import argparse
from pathlib import Path

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.config import load_config
from activevision.data.mvtec import list_categories
from activevision.data.splits import build_splits, load_manifest, save_manifest


def _real_signature(manifest) -> dict[str, set[str]]:
    return {
        name: {
            sample.path for sample in getattr(manifest, name) if not sample.synthetic
        }
        for name in ("train", "val", "test")
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    categories = config.categories or list_categories(config.dataset_root)
    for seed in config.seeds:
        for category in categories:
            if args.inventory_only:
                continue
            path = config.manifest_path(category, seed)
            before = load_manifest(path) if path.is_file() else None
            manifest = build_splits(
                config.dataset_root,
                category,
                seed=seed,
                ratios=config.split_ratios,
                n_synthetic_positives=config.n_synthetic_positives,
                cache_dir=(
                    config.cache_dir_for_seed(seed)
                    if config.n_synthetic_positives
                    else None
                ),
            )
            if before is not None and _real_signature(before) != _real_signature(
                manifest
            ):
                raise RuntimeError(
                    f"refusing to overwrite {path}: real-data partitions drifted"
                )
            save_manifest(manifest, path)
            print(f"wrote {path} -> {config.cache_dir_for_seed(seed)}")
    inventory = []
    for seed in config.seeds:
        for category in categories:
            manifest_path = config.manifest_path(category, seed)
            checkpoint_path = config.checkpoint_path(category, seed)
            inventory.append(
                {
                    "category": category,
                    "seed": seed,
                    "manifest": str(manifest_path),
                    "manifest_sha256": sha256_file(manifest_path),
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": (
                        sha256_file(checkpoint_path)
                        if checkpoint_path.is_file()
                        else None
                    ),
                }
            )
    atomic_write_json(
        config.output_dir / "artifact_inventory.json",
        {
            "artifacts": inventory,
            "provenance": experiment_provenance(
                args.config, experiment="manifest_regeneration"
            ),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
