from __future__ import annotations

import numpy as np
import pytest

from activevision.rl.env import EnvConfig
from activevision.rl.inference import ViewPrediction
from activevision.experiments.sequential_oracle import evaluate_two_step_oracle


class SizePredictor:
    embedding_dim = 2

    def predict_view(self, view, resolution):
        probability = 0.9 if min(view.shape[:2]) <= 8 else 0.1
        return ViewPrediction(
            prob=probability,
            confidence=0.9,
            embedding=np.zeros(2, dtype=np.float32),
        )


def test_two_step_oracle_measures_composed_crop_headroom() -> None:
    result = evaluate_two_step_oracle(
        np.zeros((128, 128, 3), dtype=np.uint8),
        1,
        SizePredictor(),
        EnvConfig(
            base_resolution=128,
            resolution_levels=(64, 128),
            initial_resolution=64,
            zoom_levels=(0.5, 0.25),
            min_crop_size=8,
        ),
    )
    assert result["one_step_oracle_utility"] < 0.0 or result["one_step_oracle_utility"] == 0.0
    assert result["sequential_oracle_utility"] > 0.0
    assert result["sequential_gain_over_one_step_oracle"] > 0.0
    assert "->crop:" in str(result["best_sequence"])


def test_two_step_oracle_rejects_no_candidates_only_through_config_validation() -> None:
    with pytest.raises(ValueError, match="base_resolution"):
        EnvConfig(base_resolution=128, resolution_levels=(64,))
