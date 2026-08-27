"""The kill check (spec section 6.4).

Measures how much accuracy a *perfect* policy over the agent's real discrete
action space could reach, versus full-image inference. If that headroom is
negligible, the crop/zoom premise is dead and the project stops here, cheaply.

Three selection rules are reported:

``oracle_best``
    Headline. Pick the crop whose prediction is correct if any exists,
    otherwise the most confident one. This is the achievable ceiling of the
    action space the Step 2 agent is actually given.

``best_confidence``
    A realistic non-oracle heuristic: pick the most confident crop. The gap
    between this and ``oracle_best`` is what the RL agent has to close.

``mask_centroid``
    Loose upper bound only, and explicitly unachievable: for positives it
    crops on the ground-truth defect centroid, which leaks mask information;
    for negatives no comparable rule exists, so a centre crop is used. The
    asymmetry is real and is reported alongside the number.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from activevision.aggregate import aggregate_seeds  # noqa: E402
from activevision.calibration import Calibration  # noqa: E402
from activevision.config import Config, load_config  # noqa: E402
from activevision.crops import CropBox  # noqa: E402
from activevision.data.mvtec import (  # noqa: E402
    MVTecDataset,
    load_image,
    load_mask,
)
from activevision.data.splits import Sample, load_manifest  # noqa: E402
from activevision.metrics import accuracy, macro_f1  # noqa: E402
from activevision.models.classifier import BinaryClassifier, ClassifierRunner  # noqa: E402
from activevision.seeding import new_rng, set_seed  # noqa: E402


def _loader(
    samples: list[Sample],
    config: Config,
    severity: int,
    crop: CropBox | None,
    resolution: int | None = None,
) -> DataLoader:
    dataset = MVTecDataset(
        samples,
        image_size=resolution or config.image_size,
        degrade_axis=config.degrade_axis,
        degrade_severity=severity,
        seed=config.seed,
        crop=crop,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.device == "cuda",
    )


def centroid_box(
    sample: Sample,
    image_shape: tuple[int, int],
    size: tuple[int, int],
    rng: np.random.Generator,
) -> CropBox:
    """Crop centred on the ground-truth defect centroid, or the image centre.

    Positives use the mask centroid -- this leaks label information and is why
    the resulting number is reported as an unachievable upper bound only.
    Negatives have no mask, so a centre crop is used; that asymmetry is
    inherent to the mask-centroid rule and cannot be removed.
    """
    height, width = image_shape
    box_height, box_width = size
    if sample.label == 1 and sample.mask_path is not None:
        mask = load_mask(Path(sample.mask_path))
        rows, cols = np.nonzero(mask)
        if rows.size:
            centre_y, centre_x = float(rows.mean()), float(cols.mean())
        else:
            centre_y, centre_x = height / 2, width / 2
    else:
        centre_y, centre_x = height / 2, width / 2
    top = int(np.clip(round(centre_y - box_height / 2), 0, max(0, height - box_height)))
    left = int(np.clip(round(centre_x - box_width / 2), 0, max(0, width - box_width)))
    return CropBox(left=left, top=top, width=box_width, height=box_height)


def original_image_shape(samples: list[Sample]) -> tuple[int, int]:
    """Return the shared on-disk ``(height, width)`` of a sample set.

    Crop presets must be resolved against the pre-resize image, since that is
    what :class:`MVTecDataset` slices. Mixed sizes would make one shared grid
    wrong for some images, so that is rejected rather than silently averaged.

    Raises:
        ValueError: If the samples are not all the same size.
    """
    shapes = {load_image(Path(s.path)).shape[:2] for s in samples}
    if len(shapes) != 1:
        raise ValueError(
            f"crop presets need a single image size, found {sorted(shapes)}. "
            f"Resize the category to a uniform size before running the oracle check."
        )
    return shapes.pop()


def run_category(config: Config, category: str, seed: int) -> pd.DataFrame:
    """Run the kill check for one category across every configured severity."""
    set_seed(seed)
    manifest = load_manifest(config.manifest_path(category, seed))
    samples = manifest.test
    labels = np.array([s.label for s in samples], dtype=np.int64)

    checkpoint = torch.load(
        config.checkpoint_path(category, seed), map_location="cpu", weights_only=True
    )
    model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    runner = ClassifierRunner(model, device=config.device)
    # Cost is the denominator of every matched-budget comparison, so exclude
    # CUDA lazy-init from the first timed call.
    runner.warmup(config.image_size, config.batch_size)

    grid = config.crop_grid
    # Crops are applied by MVTecDataset to the ORIGINAL on-disk image, before
    # the resize to image_size. Deriving boxes from the resized shape would
    # confine every "quadrant" preset to the top-left corner of the real frame
    # and silently understate headroom, so resolve them against the true size.
    image_shape = original_image_shape(samples)
    boxes = grid.all_boxes(image_shape)
    tightest = boxes[-1]
    # The resolution levels the agent can select, mirroring EnvConfig.
    resolutions = tuple(sorted({config.image_size // 2, config.image_size}))

    # One rule per severity: a model's miscalibration under heavy blur is not
    # the same as its miscalibration on clean images, so a single rule fitted at
    # severity 0 would be wrong exactly where the headroom is largest.
    calibrations = checkpoint.get("calibration") or {}

    rows: list[dict[str, object]] = []
    for severity in config.severities:
        calibration = Calibration.from_dict(calibrations.get(str(severity)))
        # --- Baseline A: one full-image pass -------------------------------
        _, full, full_seconds = runner.predict_loader(
            _loader(samples, config, severity, None)
        )
        full_pred = calibration.predict(full.prob)
        baseline_accuracy = accuracy(labels, full_pred)

        # --- Every view the agent can actually reach ------------------------
        # The candidate set must span the agent's WHOLE action space, not just
        # crops:
        #   * the full image, because STOP is legal on the first step -- the
        #     agent can always fall back to the full-frame answer;
        #   * every resolution level, because SET_RESOLUTION is an action.
        # Omitting either makes the oracle an UNDER-estimate of a ceiling it is
        # supposed to bound. Measured concretely: with resolutions excluded the
        # ceiling read 0.636 on weave/severity 4 while a trained policy reached
        # 0.989, simply by dropping to 64px -- downsampling a heavily blurred
        # image discards frequencies that now carry only blur artefacts.
        views: list[tuple[CropBox | None, int]] = [
            (None, resolution) for resolution in resolutions
        ] + [(box, resolution) for box in boxes for resolution in resolutions]

        probs = np.zeros((len(samples), len(views)), dtype=np.float64)
        confidences = np.zeros_like(probs)
        crop_seconds = 0.0
        for column, (box, resolution) in enumerate(views):
            if box is None and resolution == config.image_size:
                probs[:, column] = full.prob
                confidences[:, column] = full.confidence
                continue
            _, prediction, seconds = runner.predict_loader(
                _loader(samples, config, severity, box, resolution)
            )
            probs[:, column] = prediction.prob
            confidences[:, column] = prediction.confidence
            crop_seconds += seconds

        predictions = calibration.predict(probs)
        correct = predictions == labels[:, None]

        # oracle_best: a correct crop if one exists, else the most confident.
        fallback = predictions[np.arange(len(samples)), confidences.argmax(axis=1)]
        oracle_pred = np.where(correct.any(axis=1), labels, fallback)

        # best_confidence: implementable, no oracle information.
        confident_pred = predictions[
            np.arange(len(samples)), confidences.argmax(axis=1)
        ]

        # mask_centroid: unachievable upper bound, leaks masks for positives.
        rng = new_rng(config.seed)
        centroid_probs = np.zeros(len(samples), dtype=np.float64)
        for index, sample in enumerate(samples):
            box = centroid_box(
                sample, image_shape, (tightest.height, tightest.width), rng
            )
            single = runner.predict(
                torch.stack(
                    [
                        MVTecDataset(
                            [sample],
                            image_size=config.image_size,
                            degrade_axis=config.degrade_axis,
                            degrade_severity=severity,
                            seed=config.seed + index,
                            crop=box,
                        )[0]["image"]
                    ]
                )
            )
            centroid_probs[index] = single.prob[0]
        centroid_pred = calibration.predict(centroid_probs)

        oracle_accuracy = accuracy(labels, oracle_pred)
        rows.append(
            {
                "category": category,
                "seed": seed,
                "severity": severity,
                "degrade_axis": config.degrade_axis,
                "n_test": len(samples),
                "n_presets": grid.n_presets,
                "n_views": len(views),
                "resolutions": list(resolutions),
                "calibration_temperature": calibration.temperature,
                "calibration_threshold": calibration.threshold,
                "weights_source": checkpoint.get("weights_source", "unknown"),
                "baseline_accuracy": baseline_accuracy,
                "baseline_macro_f1": macro_f1(labels, full_pred),
                "best_confidence_accuracy": accuracy(labels, confident_pred),
                "oracle_best_accuracy": oracle_accuracy,
                "mask_centroid_accuracy": accuracy(labels, centroid_pred),
                "headroom_pp": 100.0 * (oracle_accuracy - baseline_accuracy),
                "baseline_seconds_per_image": full_seconds,
                "gridsearch_seconds_per_image": crop_seconds,
                "compute_multiple": crop_seconds / max(1e-12, full_seconds),
            }
        )
        print(
            f"  [{category} sev {severity}] baseline {baseline_accuracy:.4f} -> "
            f"oracle {oracle_accuracy:.4f}  headroom {rows[-1]['headroom_pp']:+.2f} pp  "
            f"({rows[-1]['compute_multiple']:.1f}x compute)"
        )
    return pd.DataFrame.from_records(rows)


def plot_headroom(results: pd.DataFrame, path: Path) -> None:
    """Accuracy versus compute budget -- the headline plot (spec section 6.4)."""
    figure, axis = plt.subplots(figsize=(8, 5))
    grouped = results.groupby("severity")
    severities = sorted(results["severity"].unique())
    width = 0.25
    positions = np.arange(len(severities), dtype=np.float64)
    for offset, (column, label) in enumerate(
        [
            ("baseline_accuracy", "Baseline A (full image, 1x compute)"),
            ("best_confidence_accuracy", "Best-confidence crop (implementable)"),
            ("oracle_best_accuracy", "Oracle-best crop (ceiling)"),
        ]
    ):
        means = [grouped.get_group(s)[column].mean() for s in severities]
        axis.bar(positions + (offset - 1) * width, means, width, label=label)
    axis.set_xticks(positions)
    axis.set_xticklabels([f"severity {s}" for s in severities])
    axis.set_ylabel("accuracy")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Crop/zoom headroom over full-image inference")
    axis.legend(loc="lower left", fontsize=8)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Oracle-crop kill check")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/step1_oracle.yaml")
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    categories = config.categories or config.categories_on_disk()
    missing = [
        (c, s)
        for c in categories
        for s in config.seeds
        if not config.checkpoint_path(c, s).is_file()
    ]
    if missing:
        print(f"no trained baseline for {missing}; run train_baseline first")
        return 1

    results = pd.concat(
        [run_category(config, c, s) for s in config.seeds for c in categories],
        ignore_index=True,
    )
    results.to_csv(config.output_dir / "oracle_crop.csv", index=False)
    plot_headroom(results, config.output_dir / "headroom.png")

    threshold = config.headroom_threshold_pp
    best = float(results["headroom_pp"].max())
    print("\n" + "=" * 72)
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("=" * 72)
    print(
        f"decision rule: kill if headroom < {threshold:.1f} pp on every category and severity"
    )
    print(f"best headroom observed: {best:+.2f} pp")
    if len(config.seeds) > 1:
        spread = aggregate_seeds(
            results, keys=("category", "severity"), metrics=("headroom_pp",)
        )
        print("\nheadroom across seeds:")
        print(spread.to_string(index=False))
    if best < threshold:
        print("VERDICT: NO-GO -- crop/zoom has no headroom on this data.")
    else:
        winners = results[results["headroom_pp"] >= threshold]
        print(
            f"VERDICT: GO -- {len(winners)} of {len(results)} cells clear the threshold."
        )
        print(winners[["category", "severity", "headroom_pp"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
