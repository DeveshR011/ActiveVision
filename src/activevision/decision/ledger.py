"""Initial-state counterfactual action ledger.

The ledger enumerates every inspection action available immediately after the
mandatory cheap observation. It is deliberately label-rich offline evidence:
labels define utility targets, but none of the label-derived columns may enter
an inference-time policy feature set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from activevision.crops import CropBox, CropGrid
from activevision.decision.counterfactual import action_utility, classify_outcome
from activevision.rl.env import EnvConfig
from activevision.rl.inference import ViewPrediction, ViewPredictor
from activevision.rl.reward import action_cost


@dataclass(frozen=True)
class CandidateAction:
    """One action available from the initial full-frame state."""

    key: str
    kind: str
    resolution: int
    cost: float
    view: CropBox | None = None
    preset_id: int | None = None


def initial_actions(
    image_shape: tuple[int, int], config: EnvConfig
) -> list[CandidateAction]:
    """Enumerate STOP, resolution changes, and every initial crop action."""
    start = config.start_resolution
    grid = CropGrid(
        zoom_levels=config.zoom_levels,
        min_size=config.min_crop_size,
    )
    actions = [CandidateAction("stop", "STOP", start, 0.0)]
    for resolution in config.resolution_levels:
        if resolution != start:
            actions.append(
                CandidateAction(
                    f"resolution:{resolution}",
                    "SET_RESOLUTION",
                    resolution,
                    action_cost(resolution, config.base_resolution),
                )
            )
    for preset_id, box in enumerate(grid.all_boxes(image_shape)):
        actions.append(
            CandidateAction(
                f"crop:{preset_id}",
                "CROP",
                start,
                action_cost(start, config.base_resolution),
                view=box,
                preset_id=preset_id,
            )
        )
    return actions


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denominator == 0.0 else 1.0 - float(np.dot(a, b) / denominator)


def _action_view(image: np.ndarray, action: CandidateAction) -> np.ndarray:
    return image if action.view is None else np.ascontiguousarray(action.view.apply(image))


def build_initial_ledger_rows(
    image: np.ndarray,
    label: int,
    predictor: ViewPredictor,
    config: EnvConfig,
    *,
    metadata: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """Measure all immediate action outcomes for one image.

    The initial prediction is reused for STOP. Every other action is evaluated
    independently from the same initial state, making rows directly comparable
    and preventing earlier candidate evaluations from changing later ones.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {image.dtype} {image.shape}")
    if int(label) not in (0, 1):
        raise ValueError(f"label must be binary, got {label}")
    metadata = dict(metadata or {})
    before = predictor.predict_view(image, config.start_resolution)
    before_correct = int(before.label == int(label))
    actions = initial_actions(image.shape[:2], config)
    pending = [action for action in actions if action.kind != "STOP"]
    predict_views = getattr(predictor, "predict_views", None)
    if callable(predict_views):
        predictions = predict_views(
            [_action_view(image, action) for action in pending],
            [action.resolution for action in pending],
        )
    else:
        predictions = [
            predictor.predict_view(_action_view(image, action), action.resolution)
            for action in pending
        ]
    measured = dict(zip((action.key for action in pending), predictions))
    rows: list[dict[str, object]] = []
    for action in actions:
        after: ViewPrediction
        if action.kind == "STOP":
            after = before
        else:
            after = measured[action.key]
        after_correct = int(after.label == int(label))
        box = action.view
        rows.append(
            {
                **metadata,
                "action_key": action.key,
                "action_kind": action.kind,
                "resolution": action.resolution,
                "preset_id": action.preset_id,
                "view_left": None if box is None else box.left,
                "view_top": None if box is None else box.top,
                "view_width": image.shape[1] if box is None else box.width,
                "view_height": image.shape[0] if box is None else box.height,
                "view_fraction": (
                    1.0
                    if box is None
                    else (box.width * box.height) / float(image.shape[0] * image.shape[1])
                ),
                "label": int(label),
                "before_prob": before.prob,
                "before_confidence": before.confidence,
                "before_entropy": before.entropy,
                "before_prediction": before.label,
                "before_correct": before_correct,
                "after_prob": after.prob,
                "after_confidence": after.confidence,
                "after_entropy": after.entropy,
                "after_prediction": after.label,
                "after_correct": after_correct,
                "prob_shift": after.prob - before.prob,
                "embedding_l2": float(np.linalg.norm(after.embedding - before.embedding)),
                "embedding_cosine_distance": _cosine_distance(
                    before.embedding, after.embedding
                ),
                "outcome": classify_outcome(label, before.label, after.label).value,
                "risk_reduction": after_correct - before_correct,
                "incremental_cost": action.cost,
                "utility": action_utility(
                    before_correct,
                    after_correct,
                    action.cost,
                    cost_weight=config.reward.cost_weight,
                ),
            }
        )
    return rows
