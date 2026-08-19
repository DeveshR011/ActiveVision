"""Backbone latency / VRAM / parameter benchmark (spec sections 4 and 7.6).

The spec's argument for keeping MobileNetV3-Small as the default is an
empirical claim: ViT-S is roughly 9x the parameters and materially slower per
forward pass, and since the classifier is called at *every* RL environment
step, that multiplies into training wall-clock -- the resource a thesis
timeline actually runs out of, ahead of VRAM.

This script measures that claim on the actual card instead of citing it, and
produces the hardware-aware table spec section 7.6 asks for. It needs no
dataset and no trained weights, so it can run before anything else.

The projected-training-hours column is the one that matters for the decision:
it converts per-step latency into the number the ablation is really trading.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from activevision.models.backbone import BACKBONES, create_backbone, spec_for
from activevision.seeding import set_seed
from activevision.vram import empty_cache, snapshot


def benchmark(
    name: str,
    resolution: int,
    batch_size: int,
    device: str,
    iterations: int,
    warmup: int,
) -> dict[str, object]:
    """Measure one backbone. Uses random weights: this times compute, not accuracy."""
    empty_cache()
    baseline_mb = snapshot().allocated_mb

    model, embedding_dim, _ = create_backbone(name, pretrained=False)
    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(torch_device).eval()
    parameters = sum(p.numel() for p in model.parameters())

    batch = torch.randn(batch_size, 3, resolution, resolution, device=torch_device)
    use_amp = torch_device.type == "cuda"

    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                model(batch)
        if torch_device.type == "cuda":
            torch.cuda.synchronize()

        started = time.perf_counter()
        for _ in range(iterations):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                model(batch)
        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started

    peak_mb = snapshot().allocated_mb
    ms_per_batch = 1000.0 * elapsed / iterations
    ms_per_image = ms_per_batch / batch_size

    del model, batch
    empty_cache()

    return {
        "backbone": name,
        "source": spec_for(name).source,
        "params_m": round(parameters / 1e6, 2),
        "embedding_dim": embedding_dim,
        "resolution": resolution,
        "batch_size": batch_size,
        "ms_per_batch": round(ms_per_batch, 3),
        "ms_per_image": round(ms_per_image, 4),
        "vram_model_mb": round(peak_mb - baseline_mb, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backbone latency/VRAM benchmark")
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step1"))
    parser.add_argument(
        "--rl-steps",
        type=int,
        default=1_000_000,
        help="RL environment steps to project training wall-clock over",
    )
    args = parser.parse_args(argv)

    set_seed(0)
    print(f"device: {snapshot()}")
    print(f"resolution {args.resolution}, batch {args.batch_size}, "
          f"{args.iterations} iterations\n")

    rows: list[dict[str, object]] = []
    for name in args.backbones:
        patch = spec_for(name).patch_size
        if patch is not None and args.resolution % patch != 0:
            print(f"  skipping {name}: needs a resolution divisible by {patch}")
            continue
        try:
            row = benchmark(
                name, args.resolution, args.batch_size, args.device,
                args.iterations, args.warmup,
            )
        except ImportError as error:
            print(f"  skipping {name}: {error}")
            continue
        # The number the ablation is actually trading: one classifier call per
        # RL step, so per-image latency becomes training hours.
        row["projected_train_hours"] = round(
            row["ms_per_image"] * args.rl_steps / 1000.0 / 3600.0, 2
        )
        rows.append(row)
        print(
            f"  {name:20s} {row['params_m']:7.2f}M  "
            f"{row['ms_per_image']:8.4f} ms/img  "
            f"{row['vram_model_mb']:7.1f} MiB  "
            f"~{row['projected_train_hours']:6.2f} h / {args.rl_steps:,} steps"
        )

    if not rows:
        print("nothing benchmarked")
        return 1

    table = pd.DataFrame.from_records(rows)
    reference = table[table["backbone"] == "mobilenetv3_small"]
    if not reference.empty:
        base_latency = float(reference.iloc[0]["ms_per_image"])
        table["slowdown_vs_default"] = (table["ms_per_image"] / base_latency).round(2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "backbone_benchmark.csv"
    table.to_csv(path, index=False)

    print("\n" + table.to_string(index=False))
    print(f"\nwritten to {path}")
    print(
        "\nRead this as the spec section 4 trade-off: VRAM is not the binding "
        "constraint, projected training hours is."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
