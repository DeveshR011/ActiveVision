"""Measure whether restoration materially changes validation images or predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.calibration import Calibration
from activevision.config import load_config
from activevision.data.mvtec import MVTecDataset
from activevision.data.splits import load_manifest
from activevision.decision.counterfactual import classify_outcome, outcome_counts
from activevision.experiments.consistency_experiment import build_restorer
from activevision.models.classifier import BinaryClassifier, ClassifierRunner
from activevision.rl.inference import LocalPredictor


def divergence_metrics(
    original: np.ndarray,
    restored: np.ndarray,
    original_embedding: np.ndarray,
    restored_embedding: np.ndarray,
) -> dict[str, float]:
    """Pixel and classifier-feature distances for one restored candidate."""
    if restored.shape[:2] != original.shape[:2]:
        restored = cv2.resize(restored, (original.shape[1], original.shape[0]))
    delta = original.astype(np.float32) - restored.astype(np.float32)
    pixel_mae = float(np.mean(np.abs(delta)) / 255.0)
    pixel_rmse = float(np.sqrt(np.mean(delta**2)) / 255.0)
    a = np.asarray(original_embedding, dtype=np.float64).ravel()
    b = np.asarray(restored_embedding, dtype=np.float64).ravel()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine_distance = (
        1.0 - float(np.dot(a, b) / denominator) if denominator else float("nan")
    )
    return {
        "pixel_mae": pixel_mae,
        "pixel_rmse": pixel_rmse,
        "embedding_l2": float(np.linalg.norm(a - b)),
        "embedding_cosine_distance": cosine_distance,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument(
        "--restorer", choices=["diffusion", "stochastic"], default="diffusion"
    )
    parser.add_argument("--candidate-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--severity", type=int, default=4)
    args = parser.parse_args(argv)
    if args.max_images < 1:
        parser.error("--max-images must be positive")

    config = load_config(args.config)
    categories = config.categories_on_disk()
    rows: list[dict[str, object]] = []
    outcome_rows: list[dict[str, object]] = []
    artifact_hashes: list[dict[str, object]] = []
    restorer = build_restorer(args.restorer, config.device)
    for category in categories:
        manifest_path = config.manifest_path(category, args.split_seed)
        checkpoint_path = config.checkpoint_path(category, args.split_seed)
        artifact_hashes.append(
            {
                "category": category,
                "seed": args.split_seed,
                "manifest_sha256": sha256_file(manifest_path),
                "checkpoint_sha256": sha256_file(checkpoint_path),
            }
        )
        manifest = load_manifest(manifest_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        runner = ClassifierRunner(model, device=config.device)
        calibration = Calibration.from_dict(
            (checkpoint.get("calibration") or {}).get(str(args.severity))
        )
        predictor = LocalPredictor(runner, calibration=calibration)
        dataset = MVTecDataset(
            manifest.val,
            image_size=config.image_size,
            degrade_axis=config.degrade_axis,
            degrade_severity=args.severity,
            seed=args.split_seed,
        )
        count = min(args.max_images, len(dataset))
        indices = [int(i * len(dataset) / count) for i in range(count)]
        for index in indices:
            original_image = dataset.raw_image(index)
            original = predictor.predict_view(original_image, config.image_size)
            candidates = restorer.restore_multi(
                original_image, seeds=tuple(args.candidate_seeds)
            )
            if len(candidates) != len(args.candidate_seeds):
                raise RuntimeError(
                    f"restorer returned {len(candidates)} candidates for "
                    f"{len(args.candidate_seeds)} requested seeds"
                )
            probabilities: list[float] = []
            labels: list[int] = []
            candidate_rows: list[dict[str, float]] = []
            for candidate_seed, candidate in zip(args.candidate_seeds, candidates):
                prediction = predictor.predict_view(candidate.image, config.image_size)
                probabilities.append(prediction.prob)
                labels.append(prediction.label)
                metrics = divergence_metrics(
                    original_image,
                    candidate.image,
                    original.embedding,
                    prediction.embedding,
                )
                candidate_rows.append(metrics)
                before_correct = int(original.label == manifest.val[index].label)
                after_correct = int(prediction.label == manifest.val[index].label)
                outcome_rows.append(
                    {
                        "category": category,
                        "split_seed": args.split_seed,
                        "severity": args.severity,
                        "index": index,
                        "label": manifest.val[index].label,
                        "restorer": args.restorer,
                        "candidate_seed": candidate_seed,
                        "original_prob": original.prob,
                        "original_confidence": original.confidence,
                        "original_entropy": original.entropy,
                        "original_prediction": original.label,
                        "original_correct": before_correct,
                        "restored_prob": prediction.prob,
                        "restored_confidence": prediction.confidence,
                        "restored_entropy": prediction.entropy,
                        "restored_prediction": prediction.label,
                        "restored_correct": after_correct,
                        "risk_reduction": after_correct - before_correct,
                        "outcome": classify_outcome(
                            manifest.val[index].label,
                            original.label,
                            prediction.label,
                        ).value,
                        "restoration_seconds": candidate.seconds,
                        "load_seconds": candidate.load_seconds,
                        **metrics,
                    }
                )
            rows.append(
                {
                    "category": category,
                    "split_seed": args.split_seed,
                    "severity": args.severity,
                    "index": index,
                    "label": manifest.val[index].label,
                    "restorer": args.restorer,
                    "original_prob": original.prob,
                    "prob_std": float(np.std(probabilities)),
                    "prob_range": float(np.ptp(probabilities)),
                    "mean_abs_prob_shift": float(
                        np.mean(np.abs(np.asarray(probabilities) - original.prob))
                    ),
                    "class_flip_rate": float(
                        np.mean(np.asarray(labels) != original.label)
                    ),
                    **{
                        key: float(np.nanmean([row[key] for row in candidate_rows]))
                        for key in candidate_rows[0]
                    },
                }
            )
        print(f"[{category}] measured {count} validation images")
    if hasattr(restorer, "unload"):
        restorer.unload()

    table = pd.DataFrame.from_records(rows)
    outcomes = pd.DataFrame.from_records(outcome_rows)
    output = config.output_dir / f"restoration_divergence_{args.restorer}.csv"
    outcome_output = (
        config.output_dir / f"restoration_outcomes_{args.restorer}.csv"
    )
    atomic_write_csv(output, table)
    atomic_write_csv(outcome_output, outcomes)
    metrics = [
        "pixel_mae",
        "pixel_rmse",
        "embedding_l2",
        "embedding_cosine_distance",
        "prob_std",
        "prob_range",
        "mean_abs_prob_shift",
        "class_flip_rate",
    ]
    atomic_write_json(
        config.output_dir / f"restoration_divergence_{args.restorer}.json",
        {
            "split": "validation",
            "n": len(table),
            "severity": args.severity,
            "restorer": args.restorer,
            "means": {name: float(table[name].mean()) for name in metrics},
            "candidate_outcomes": outcome_counts(outcomes["outcome"].tolist()),
            "candidate_rows": len(outcomes),
            "artifact_hashes": artifact_hashes,
            "provenance": experiment_provenance(
                args.config, experiment="restoration_divergence"
            ),
        },
    )
    print(f"wrote {output}")
    print(f"wrote {outcome_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
