"""Run the whole pipeline end to end, in dependency order.

Each stage is skipped if its outputs already exist, unless ``--force`` is given,
so an interrupted run resumes rather than starting over.

Order matters and is not arbitrary:

1. ``preflight``  -- spec section 11.3. Cheap, and catches most of the failures
   that otherwise waste hours.
2. ``defect_stats`` -- picks which categories are worth testing, before any
   model exists.
3. ``baseline``   -- Baseline A, and the denominator every later cost is
   measured against.
4. ``oracle``     -- the go/no-go headroom number.
5. ``cascade``    -- Baseline E, the non-RL competitor.
5b. ``compare_baselines`` -- A through E on every degradation axis, including
   the random sanity floor.
6b. ``tune_ppo``  -- PPO hyperparameters, fitted on validation so the RL side is
   tuned as carefully as the cascade's thresholds are.
6. ``consistency`` -- does agreement predict error (spec section 7.4).
7. ``pareto``     -- the headline accuracy-versus-compute plot.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from activevision.config import load_config

PYTHON = [sys.executable]


def stage(
    name: str, command: list[str], marker: Path | None, force: bool
) -> tuple[str, float, int]:
    """Run one stage, skipping it when its output marker already exists."""
    if marker is not None and marker.exists() and not force:
        print(f"[skip] {name} (found {marker.name})")
        return name, 0.0, 0

    print(f"\n{'=' * 70}\n[run ] {name}\n{'=' * 70}")
    started = time.perf_counter()
    result = subprocess.run(command, check=False)
    elapsed = time.perf_counter() - started
    status = "ok" if result.returncode == 0 else f"FAILED ({result.returncode})"
    print(f"[{status}] {name} in {elapsed:.1f}s")
    return name, elapsed, result.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the full ActiveVision pipeline")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/train_full_smallcnn.yaml")
    )
    parser.add_argument(
        "--force", action="store_true", help="re-run stages that already have outputs"
    )
    parser.add_argument("--skip", nargs="*", default=[], help="stage names to skip")
    parser.add_argument("--pareto-timesteps", type=int, default=15000)
    parser.add_argument("--tune-timesteps", type=int, default=16000)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="override the config's seeds; every stage runs across all of them",
    )
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--allow-legacy-pipeline",
        action="store_true",
        help="explicitly run the deprecated pre-VOI orchestration path",
    )
    args = parser.parse_args(argv)
    if not args.allow_legacy_pipeline:
        print(
            "run_all.py is deprecated because it predates the frozen VOI and "
            "training-authorization gates. Use "
            "scripts/run_pretraining_protocol.ps1 instead."
        )
        return 2

    config = load_config(args.config)
    out = config.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cfg = ["--config", str(args.config)]

    seeds = args.seeds or config.seeds
    if args.seeds:
        # Stages read seeds from the config, so an override is written through
        # rather than passed per-stage -- otherwise one stage could run a
        # different seed set from the next and the results would not align.
        import yaml

        override = out / "config_with_seeds.yaml"
        data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        data["seeds"] = list(args.seeds)
        override.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        cfg = ["--config", str(override)]
        print(f"seed override {args.seeds} written to {override}")
    print(f"seeds: {seeds}")

    stages: list[tuple[str, list[str], Path | None]] = [
        ("preflight", PYTHON + ["scripts/preflight.py", *cfg], None),
        (
            "defect_stats",
            PYTHON
            + [
                "-m",
                "activevision.experiments.defect_stats",
                "--dataset-root",
                str(config.dataset_root),
                "--output-dir",
                str(out),
            ],
            out / "defect_area_by_category.csv",
        ),
        (
            "baseline",
            PYTHON + ["-m", "activevision.experiments.train_baseline", *cfg],
            out / "baseline_a.csv",
        ),
        (
            "oracle",
            PYTHON + ["-m", "activevision.experiments.oracle_crop", *cfg],
            out / "oracle_crop.csv",
        ),
        (
            "cascade",
            PYTHON + ["-m", "activevision.experiments.cascade_baseline", *cfg],
            out / "cascade_calibration_v1.json",
        ),
        (
            "compare_baselines",
            PYTHON + ["-m", "activevision.experiments.compare_baselines", *cfg],
            out / "compare_baselines_calibration_v1.json",
        ),
        (
            "tune_ppo_pilot",
            PYTHON
            + [
                "scripts/tune_ppo.py",
                *cfg,
                "--stage",
                "pilot",
                "--category",
                config.categories[0],
                "--timesteps",
                str(args.tune_timesteps),
            ],
            out / f"ppo_tuning_{config.categories[0]}_pilot.csv",
        ),
        (
            "tune_ppo_shortlist",
            PYTHON
            + [
                "scripts/tune_ppo.py",
                *cfg,
                "--stage",
                "shortlist",
                "--pilot-category",
                config.categories[0],
                "--category",
                "all",
                "--timesteps",
                str(args.tune_timesteps),
            ],
            out / f"ppo_tuning_complete_s{seeds[0]}.json",
        ),
        (
            "consistency",
            PYTHON
            + [
                "-m",
                "activevision.experiments.consistency_experiment",
                *cfg,
                "--restorer",
                "diffusion",
            ],
            out / "consistency_calibration_v1_diffusion.json",
        ),
        (
            "pareto",
            PYTHON
            + [
                "-m",
                "activevision.experiments.pareto_sweep",
                *cfg,
                "--timesteps",
                str(args.pareto_timesteps),
                "--category",
                config.categories[0],
            ],
            out / f"pareto_calibration_v1_{config.categories[0]}_s{seeds[0]}.json",
        ),
    ]

    results: list[tuple[str, float, int]] = []
    for name, command, marker in stages:
        if name in args.skip:
            print(f"[skip] {name} (requested)")
            continue
        outcome = stage(name, command, marker, args.force)
        results.append(outcome)
        if outcome[2] != 0 and args.stop_on_error:
            print(f"\nstopping: {name} failed")
            break

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for name, elapsed, code in results:
        state = "ok     " if code == 0 else f"FAILED({code})"
        print(f"  {state}  {name:14s} {elapsed:8.1f}s")

    failures = [name for name, _, code in results if code != 0]
    if failures:
        print(f"\n{len(failures)} stage(s) failed: {failures}")
        return 1
    print(f"\nall stages ok. Artefacts in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
