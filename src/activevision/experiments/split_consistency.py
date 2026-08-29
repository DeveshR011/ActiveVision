"""Create source-grouped abstention calibration and untouched test artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_csv, atomic_write_json, experiment_provenance, sha256_file
from activevision.config import load_config
from activevision.data.splits import load_manifest
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.splits import attach_splits, build_split_manifest


def restore_source_identity(table: pd.DataFrame, config_path: Path) -> pd.DataFrame:
    """Recover identities for legacy rows whose deterministic order was recorded."""
    config = load_config(config_path)
    table = table.copy()
    if {"sample_index", "sample_path"} <= set(table.columns):
        return table
    rows: list[pd.DataFrame] = []
    for (category, seed, severity), frame in table.groupby(
        ["category", "seed", "severity"], sort=False
    ):
        manifest = load_manifest(config.manifest_path(str(category), int(seed)))
        if len(frame) != len(manifest.test):
            raise ValueError(
                f"cannot reconstruct {category}/s{seed}/sev{severity}: "
                f"{len(frame)} rows versus {len(manifest.test)} manifest samples"
            )
        restored = frame.copy()
        restored["sample_index"] = range(len(frame))
        restored["sample_path"] = [sample.path for sample in manifest.test]
        rows.append(restored)
    return pd.concat(rows, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol.yaml"))
    parser.add_argument("--input", type=Path, default=Path("outputs/mvtec/consistency_raw_diffusion.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mvtec"))
    args = parser.parse_args(argv)

    protocol = load_voi_protocol(args.protocol)
    table = restore_source_identity(pd.read_csv(args.input), args.config)
    manifest = build_split_manifest(table, ratios=protocol.split_ratios, seed=protocol.split_seed)
    table = attach_splits(table, manifest)
    prefix = args.output_dir
    combined = prefix / "consistency_split_diffusion.csv"
    calibration = prefix / "consistency_calibration_diffusion.csv"
    test = prefix / "consistency_test_diffusion.csv"
    manifest_path = prefix / "abstention_split_manifest.csv"
    atomic_write_csv(combined, table)
    atomic_write_csv(calibration, table[table["protocol_split"] == "calibration"])
    atomic_write_csv(test, table[table["protocol_split"] == "test"])
    atomic_write_csv(manifest_path, manifest)
    summary = {
        "status": "ABSTENTION_SPLITS_FROZEN",
        "training_performed": False,
        "source_images": len(manifest),
        "calibration_rows": int((table["protocol_split"] == "calibration").sum()),
        "test_rows": int((table["protocol_split"] == "test").sum()),
        "source_leakage": False,
        "input_sha256": sha256_file(args.input),
        "protocol_sha256": sha256_file(args.protocol),
        "manifest_sha256": sha256_file(manifest_path),
        "provenance": experiment_provenance(args.config, experiment="split_consistency"),
    }
    atomic_write_json(manifest_path.with_suffix(".json"), summary)
    print(f"abstention split PASS: {summary['calibration_rows']} calibration, {summary['test_rows']} test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
