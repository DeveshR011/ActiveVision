"""Measure real restoration tier costs (spec sections 4 and 7.6).

``activevision.rl.env.DEFAULT_TIER_COSTS`` ships with placeholder prices. A
wrong price does not crash: it silently changes what the agent economises
against, so the policy optimises a cost model that does not match the hardware
and every Pareto curve drawn from it is wrong. This script replaces the guesses
with measurements.

Costs are expressed in units of one base-resolution classifier forward pass,
the same unit the RL reward and the cascade baseline use, so all three land on
one axis.

Tier 3's number includes the model load/unload swap, reported separately as
well, because spec section 4 requires the swap latency to be part of the cost
metric rather than treated as rounding error.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from activevision.models.classifier import BinaryClassifier, ClassifierRunner
from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.restoration.base import Tier, TierUnavailable
from activevision.restoration.classical import (
    ClassicalRestorer,
    StochasticClassicalRestorer,
)
from activevision.seeding import new_rng, set_seed
from activevision.vram import empty_cache, snapshot


def measure_reference_pass(
    backbone: str, resolution: int, iterations: int, device: str
) -> float:
    """Seconds for one classifier forward pass -- the unit everything else uses."""
    model = BinaryClassifier(backbone, pretrained=False)
    runner = ClassifierRunner(model, device=device)
    runner.warmup(resolution)
    batch = torch.zeros(1, 3, resolution, resolution)

    started = time.perf_counter()
    for _ in range(iterations):
        runner.predict(batch)
    if runner.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) / iterations

    del runner, model
    empty_cache()
    return elapsed


def measure_restorer(
    restorer, image: np.ndarray, iterations: int, seeds: tuple[int, ...]
):
    """Return ``(mean_seconds, mean_load_seconds, peak_vram_mb)`` for one tier."""
    empty_cache()
    baseline_mb = snapshot().allocated_mb

    # One warm call so a lazy import or first-touch allocation is not timed.
    if hasattr(restorer, "restore_multi"):
        restorer.restore_multi(image, seeds=seeds[:1])
    else:
        restorer.restore(image, seed=0)

    durations: list[float] = []
    loads: list[float] = []
    for _ in range(iterations):
        if hasattr(restorer, "restore_multi"):
            results = restorer.restore_multi(image, seeds=seeds)
            durations.append(sum(r.seconds for r in results))
            loads.append(sum(r.load_seconds for r in results))
        else:
            result = restorer.restore(image, seed=0)
            durations.append(result.seconds)
            loads.append(result.load_seconds)

    peak_mb = snapshot().allocated_mb - baseline_mb
    empty_cache()
    return float(np.mean(durations)), float(np.mean(loads)), float(peak_mb)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate restoration tier costs")
    parser.add_argument("--backbone", default="smallcnn")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--tier2-weights", type=Path, default=None)
    parser.add_argument(
        "--tier3", choices=["diffusion", "stochastic", "skip"], default="stochastic"
    )
    parser.add_argument(
        "--tier3-residency",
        choices=["resident", "swapped", "both"],
        default="both",
        help="measure the model kept loaded, loaded per call, or both",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step1"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/mvtec.yaml"),
        help="config captured in provenance (measurement parameters remain CLI-controlled)",
    )
    args = parser.parse_args(argv)

    set_seed(0)
    rng = new_rng(0)
    image = rng.integers(0, 255, (args.resolution, args.resolution, 3), dtype=np.uint8)
    seeds = tuple(args.seeds)

    reference = measure_reference_pass(
        args.backbone, args.resolution, max(20, args.iterations), args.device
    )
    print(
        f"reference forward pass: {reference * 1000:.3f} ms ({args.backbone} @ {args.resolution})\n"
    )

    rows: list[dict[str, object]] = []

    def record(
        tier: Tier,
        label: str,
        restorer,
        n_calls: int,
        pricing: str = "default",
    ) -> None:
        try:
            seconds, load_seconds, vram_mb = measure_restorer(
                restorer, image, args.iterations, seeds
            )
        except TierUnavailable as error:
            print(f"  {tier.name:18s} UNAVAILABLE: {str(error).splitlines()[0]}")
            return
        # Restoration cost plus the classifier passes it forces (one per
        # candidate), all divided by the reference pass.
        total_seconds = seconds + load_seconds
        rows.append(
            {
                "tier": tier.name,
                "implementation": label,
                "pricing": pricing,
                "seconds": seconds,
                "load_seconds": load_seconds,
                "total_seconds": total_seconds,
                "n_classifier_calls": n_calls,
                "cost_units": total_seconds / reference,
                "vram_mb": vram_mb,
            }
        )
        print(
            f"  {tier.name:18s} {total_seconds * 1000:9.2f} ms "
            f"(load {load_seconds * 1000:7.2f} ms)  "
            f"= {rows[-1]['cost_units']:8.2f} passes  {vram_mb:7.1f} MiB"
        )

    record(Tier.CLASSICAL, "ClassicalRestorer", ClassicalRestorer(), 1)

    if args.tier2_weights is not None:
        from activevision.restoration.superres import SuperResolutionRestorer

        try:
            record(
                Tier.SUPER_RESOLUTION,
                args.tier2_weights.name,
                SuperResolutionRestorer(args.tier2_weights, device=args.device),
                1,
            )
        except TierUnavailable as error:
            print(f"  SUPER_RESOLUTION   UNAVAILABLE: {str(error).splitlines()[0]}")
    else:
        print("  SUPER_RESOLUTION   skipped (pass --tier2-weights to a spandrel .pth)")

    if args.tier3 == "diffusion":
        from activevision.restoration.diffusion import (
            DEFAULT_REVISION,
            DiffusionConfig,
            DiffusionRestorer,
        )

        residencies = (
            ("resident", "swapped")
            if args.tier3_residency == "both"
            else (args.tier3_residency,)
        )
        for residency in residencies:
            record(
                Tier.GENERATIVE,
                "sd-turbo",
                DiffusionRestorer(
                    DiffusionConfig(
                        device=args.device,
                        keep_resident=residency == "resident",
                    )
                ),
                len(seeds),
                pricing=residency,
            )
    elif args.tier3 == "stochastic":
        record(
            Tier.GENERATIVE,
            "stochastic-classical",
            StochasticClassicalRestorer(),
            len(seeds),
        )

    if not rows:
        print("nothing measured")
        return 1

    table = pd.DataFrame.from_records(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(args.output_dir / "tier_costs.csv", table)

    calibrated: dict[str, float] = {}
    for tier, group in table.groupby("tier"):
        preferred = group[group["pricing"] == "swapped"]
        row = preferred.iloc[0] if not preferred.empty else group.iloc[0]
        calibrated[str(tier)] = round(float(row["cost_units"]), 4)
    tier3_pricings = {
        str(row["pricing"]): round(float(row["cost_units"]), 4)
        for _, row in table[table["tier"] == Tier.GENERATIVE.name].iterrows()
        if row["pricing"] in {"resident", "swapped"}
    }
    provenance = experiment_provenance(args.config, experiment="calibrate_tier_costs")
    provenance["measurement"] = {
        "iterations": args.iterations,
        "seeds": list(seeds),
        "tier2_weights": str(args.tier2_weights.resolve())
        if args.tier2_weights
        else None,
        "tier2_weights_sha256": sha256_file(args.tier2_weights)
        if args.tier2_weights and args.tier2_weights.is_file()
        else None,
        "tier3": args.tier3,
        "tier3_model_revision": DEFAULT_REVISION if args.tier3 == "diffusion" else None,
        "tier3_residency": args.tier3_residency,
        "device": args.device,
    }
    atomic_write_json(
        args.output_dir / "tier_costs.json",
        {
            "reference_seconds": reference,
            "backbone": args.backbone,
            "resolution": args.resolution,
            "tier_costs": calibrated,
            "tier3_pricings": tier3_pricings,
            "provenance": provenance,
        },
    )

    print("\ncalibrated tier_costs (base-forward-pass units):")
    for tier, cost in calibrated.items():
        print(f"  Tier.{tier}: {cost}")
    print(
        f"\nwritten to {args.output_dir / 'tier_costs.json'}\n"
        "Put these in the config's tier_costs before reporting a Pareto curve; "
        "the defaults in rl/env.py are placeholders."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
