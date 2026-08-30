"""Measure label-aware two-step inspection headroom on frozen VOI test states.

This is an oracle ceiling, never a deployable policy: labels select the best
measured sequence after inference.  It deliberately excludes restoration from
the second step because the MVP has counterfactual restoration evidence only
for the initial full-frame state.  That restriction is recorded in the output
and can be relaxed by future research after matching evidence is collected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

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
from activevision.crops import CropBox
from activevision.data.degrade import degrade, resolution_scale
from activevision.data.mvtec import load_image
from activevision.decision.ledger import initial_actions
from activevision.models.classifier import BinaryClassifier, ClassifierRunner
from activevision.rl.actions import compose_crop
from activevision.rl.config import load_rl_config
from activevision.rl.env import EnvConfig
from activevision.rl.inference import BatchedPredictor, ViewPredictor
from activevision.rl.reward import action_cost

STATE_COLUMNS = ("category", "split_seed", "severity", "sample_index")
SEQUENTIAL_ORACLE_SCHEMA_VERSION = 1


def _predict_many(
    predictor: ViewPredictor, views: list[np.ndarray], resolutions: list[int]
):
    batched = getattr(predictor, "predict_views", None)
    if callable(batched):
        return batched(views, resolutions)
    return [
        predictor.predict_view(view, resolution)
        for view, resolution in zip(views, resolutions)
    ]


def evaluate_two_step_oracle(
    image: np.ndarray,
    label: int,
    predictor: ViewPredictor,
    config: EnvConfig,
) -> dict[str, float | int | str]:
    """Exhaustively score legal one- and two-step inspection sequences."""
    before = predictor.predict_view(image, config.start_resolution)
    before_correct = int(before.label == label)
    full = CropBox(0, 0, image.shape[1], image.shape[0])
    first_actions = [
        action for action in initial_actions(image.shape[:2], config) if action.kind != "STOP"
    ]
    first_views = [
        image if action.view is None else np.ascontiguousarray(action.view.apply(image))
        for action in first_actions
    ]
    first_predictions = _predict_many(
        predictor, first_views, [action.resolution for action in first_actions]
    )
    best_one = 0.0
    best_two = 0.0
    best_sequence = "STOP"
    second_views: list[np.ndarray] = []
    second_resolutions: list[int] = []
    second_metadata: list[tuple[float, str]] = []
    for action, prediction in zip(first_actions, first_predictions):
        first_view = full if action.view is None else action.view
        first_cost = float(action.cost)
        utility = int(prediction.label == label) - before_correct - config.reward.cost_weight * first_cost
        if utility > best_one:
            best_one = utility
        if utility > best_two:
            best_two = utility
            best_sequence = action.key
        visited = {
            (full.as_tuple(), config.start_resolution),
            (first_view.as_tuple(), action.resolution),
        }
        for resolution in config.resolution_levels:
            key = (first_view.as_tuple(), resolution)
            if resolution == action.resolution or key in visited:
                continue
            second_views.append(np.ascontiguousarray(first_view.apply(image)))
            second_resolutions.append(resolution)
            second_metadata.append(
                (
                    first_cost + action_cost(resolution, config.base_resolution),
                    f"{action.key}->resolution:{resolution}",
                )
            )
        for preset_id in range(config_grid(config).n_presets):
            candidate = compose_crop(first_view, config_grid(config), preset_id)
            key = (candidate.as_tuple(), action.resolution)
            if candidate == first_view or key in visited:
                continue
            second_views.append(np.ascontiguousarray(candidate.apply(image)))
            second_resolutions.append(action.resolution)
            second_metadata.append(
                (
                    first_cost + action_cost(action.resolution, config.base_resolution),
                    f"{action.key}->crop:{preset_id}",
                )
            )
    second_predictions = _predict_many(predictor, second_views, second_resolutions)
    for prediction, (total_cost, sequence) in zip(second_predictions, second_metadata):
        utility = int(prediction.label == label) - before_correct - config.reward.cost_weight * total_cost
        if utility > best_two:
            best_two = utility
            best_sequence = sequence
    initial_cost = action_cost(config.start_resolution, config.base_resolution)
    return {
        "before_correct": before_correct,
        "one_step_oracle_utility": float(best_one),
        "sequential_oracle_utility": float(best_two),
        "sequential_gain_over_one_step_oracle": float(best_two - best_one),
        "sequential_objective": float(before_correct + best_two - config.reward.cost_weight * initial_cost),
        "best_sequence": best_sequence,
        "candidate_sequences": len(first_actions) + len(second_metadata) + 1,
    }


def config_grid(config: EnvConfig):
    """Construct the same crop grid as the environment without an environment."""
    from activevision.crops import CropGrid

    return CropGrid(zoom_levels=config.zoom_levels, min_size=config.min_crop_size)


def _state_table(ledger: pd.DataFrame) -> pd.DataFrame:
    required = {
        *STATE_COLUMNS,
        "sample_path",
        "sample_id",
        "protocol_split",
        "label",
        "hardware_profile",
        "action_kind",
    }
    missing = required - set(ledger.columns)
    if missing:
        raise ValueError(f"sequential oracle ledger is missing {sorted(missing)}")
    rows = ledger[
        (ledger["protocol_split"] == "test")
        & (ledger["hardware_profile"] == "resident")
        & (ledger["action_kind"] == "STOP")
    ].copy()
    if rows.duplicated(list(STATE_COLUMNS)).any():
        raise ValueError("sequential oracle has duplicate test states")
    return rows.sort_values(list(STATE_COLUMNS), kind="mergesort")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol.yaml"))
    parser.add_argument("--ledger", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mvtec/sequential_oracle.csv"))
    parser.add_argument("--max-states", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.max_states is not None and args.max_states < 1:
        parser.error("--max-states must be positive")
    base, env_config, _ = load_rl_config(args.config)
    states = _state_table(pd.read_csv(args.ledger))
    if args.max_states is not None:
        states = states.head(args.max_states)
    protocol_hash = hashlib.sha256(
        json.dumps(
            {
                "schema_version": SEQUENTIAL_ORACLE_SCHEMA_VERSION,
                "config": sha256_file(args.config),
                "protocol": sha256_file(args.protocol),
                "ledger": sha256_file(args.ledger),
                "scope": "two_step_inspection_only_frozen_voi_test",
                "max_states": args.max_states,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    block_dir = args.output.parent / "sequential_oracle_blocks"
    block_dir.mkdir(parents=True, exist_ok=True)
    completed: list[Path] = []
    for keys, frame in states.groupby(["category", "split_seed", "severity"], sort=True):
        category, seed, severity = str(keys[0]), int(keys[1]), int(keys[2])
        block = block_dir / f"{category}_s{seed}_sev{severity}.csv"
        marker = block.with_suffix(".json")
        if not args.force and block.is_file() and marker.is_file():
            metadata = json.loads(marker.read_text(encoding="utf-8"))
            if metadata.get("protocol_hash") == protocol_hash:
                completed.append(block)
                print(f"[{category} s{seed} sev{severity}] resume")
                continue
        checkpoint = torch.load(
            base.checkpoint_path(category, seed), map_location="cpu", weights_only=True
        )
        model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        calibration = Calibration.from_dict(
            (checkpoint.get("calibration") or {}).get(str(severity))
        )
        predictor = BatchedPredictor(
            ClassifierRunner(model, device=base.device),
            max_batch=base.batch_size,
            calibration=calibration,
        )
        rows: list[dict[str, object]] = []
        for state in frame.itertuples(index=False):
            image = load_image(Path(state.sample_path))
            if base.degrade_axis is not None and severity > 0:
                image = degrade(
                    image,
                    base.degrade_axis,
                    severity,
                    seed + int(state.sample_index),
                    scale=resolution_scale(min(image.shape[:2]), env_config.base_resolution),
                )
            rows.append(
                {
                    "category": category,
                    "split_seed": seed,
                    "severity": severity,
                    "sample_index": int(state.sample_index),
                    "sample_id": state.sample_id,
                    **evaluate_two_step_oracle(
                        image, int(state.label), predictor, env_config
                    ),
                }
            )
        atomic_write_csv(block, pd.DataFrame.from_records(rows))
        atomic_write_json(
            marker,
            {"protocol_hash": protocol_hash, "rows": len(rows), "training_performed": False},
        )
        completed.append(block)
        print(f"[{category} s{seed} sev{severity}] wrote {len(rows)} states")
    results = pd.concat([pd.read_csv(path) for path in completed], ignore_index=True)
    atomic_write_csv(args.output, results)
    summary = {
        "status": "SEQUENTIAL_ORACLE_EVALUATED",
        "schema_version": SEQUENTIAL_ORACLE_SCHEMA_VERSION,
        "training_performed": False,
        "population": "frozen_voi_test_sources",
        "scope": "two_step_inspection_only",
        "restoration_scope": "initial_state_only_not_composed",
        "n": len(results),
        "sequential_objective": float(results["sequential_objective"].mean()),
        "one_step_oracle_utility": float(results["one_step_oracle_utility"].mean()),
        "sequential_oracle_utility": float(results["sequential_oracle_utility"].mean()),
        "gain_over_one_step_oracle": float(
            results["sequential_gain_over_one_step_oracle"].mean()
        ),
        "protocol_hash": protocol_hash,
        "input_hashes": {
            "config": sha256_file(args.config),
            "protocol": sha256_file(args.protocol),
            "ledger": sha256_file(args.ledger),
        },
        "provenance": experiment_provenance(args.config, experiment="sequential_oracle"),
    }
    atomic_write_json(args.output.with_suffix(".json"), summary)
    print(
        f"sequential oracle: n={len(results)} objective={summary['sequential_objective']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
