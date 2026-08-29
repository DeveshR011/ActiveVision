from __future__ import annotations

import numpy as np

from activevision.decision.ledger import build_initial_ledger_rows, initial_actions
from activevision.rl.env import EnvConfig
from activevision.rl.inference import ViewPrediction
from activevision.rl.reward import RewardConfig


class ResolutionPredictor:
    embedding_dim = 2

    def predict_view(self, view: np.ndarray, resolution: int) -> ViewPrediction:
        probability = 0.8 if resolution >= 64 else 0.2
        return ViewPrediction(
            prob=probability,
            confidence=0.8,
            embedding=np.array([probability, view.mean() / 255.0], dtype=np.float32),
        )


def ledger_config() -> EnvConfig:
    return EnvConfig(
        base_resolution=64,
        resolution_levels=(32, 64),
        zoom_levels=(0.5,),
        min_crop_size=8,
        reward=RewardConfig(cost_weight=0.1),
    )


def test_initial_actions_match_actions_available_after_reset() -> None:
    actions = initial_actions((64, 64), ledger_config())
    assert [action.kind for action in actions] == [
        "STOP",
        "SET_RESOLUTION",
        "CROP",
        "CROP",
        "CROP",
        "CROP",
    ]
    assert actions[0].cost == 0.0
    assert actions[1].cost == 1.0
    assert all(action.cost == 0.25 for action in actions[2:])


def test_ledger_records_helpful_resolution_and_costed_stable_crops() -> None:
    rows = build_initial_ledger_rows(
        np.zeros((64, 64, 3), dtype=np.uint8),
        label=1,
        predictor=ResolutionPredictor(),
        config=ledger_config(),
        metadata={"sample_index": 3},
    )
    by_key = {row["action_key"]: row for row in rows}
    assert by_key["stop"]["outcome"] == "stable_wrong"
    assert by_key["stop"]["utility"] == 0.0
    assert by_key["resolution:64"]["outcome"] == "helpful"
    assert by_key["resolution:64"]["utility"] == 0.9
    assert by_key["crop:0"]["outcome"] == "stable_wrong"
    assert by_key["crop:0"]["utility"] == -0.025
    assert all(row["sample_index"] == 3 for row in rows)
