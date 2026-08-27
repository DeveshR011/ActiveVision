"""Prediction-seam tests, including checkpoint decision provenance."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from activevision.calibration import Calibration
from activevision.rl.inference import BatchedPredictor, LocalPredictor, ViewPrediction


class _Runner:
    model = SimpleNamespace(embedding_dim=3)

    def predict(self, images):
        count = len(images)
        return SimpleNamespace(
            prob=np.full(count, 0.6),
            confidence=np.full(count, 0.6),
            embedding=np.zeros((count, 3), dtype=np.float32),
        )


def test_local_predictor_preserves_the_checkpoint_decision_rule() -> None:
    predictor = LocalPredictor(_Runner(), calibration=Calibration(threshold=0.7))
    prediction = predictor.predict_view(np.zeros((8, 8, 3), np.uint8), 8)
    assert prediction.prob == 0.6
    assert prediction.label == 0


def test_batched_predictor_preserves_the_checkpoint_decision_rule() -> None:
    predictor = BatchedPredictor(
        _Runner(), max_batch=4, calibration=Calibration(threshold=0.7)
    )
    predictions = predictor.predict_views(
        [np.zeros((8, 8, 3), np.uint8)] * 2, [8, 8]
    )
    assert [prediction.label for prediction in predictions] == [0, 0]


@pytest.mark.parametrize("bad", (np.nan, np.inf, -0.1, 1.1))
def test_prediction_rejects_invalid_probabilities(bad: float) -> None:
    with pytest.raises(ValueError, match="prob"):
        ViewPrediction(bad, 0.8, np.zeros(3, np.float32))


def test_prediction_rejects_non_finite_embeddings() -> None:
    with pytest.raises(ValueError, match="embedding"):
        ViewPrediction(0.5, 0.5, np.array([0.0, np.nan]))


@pytest.mark.parametrize("resolution", (0, -1))
def test_predictors_reject_non_positive_resolutions(resolution: int) -> None:
    view = np.zeros((8, 8, 3), np.uint8)
    with pytest.raises(ValueError, match="resolution"):
        LocalPredictor(_Runner()).predict_view(view, resolution)
    with pytest.raises(ValueError, match="resolution"):
        BatchedPredictor(_Runner()).predict_views([view], [resolution])


def test_batched_predictor_rejects_malformed_views() -> None:
    with pytest.raises(ValueError, match="uint8"):
        BatchedPredictor(_Runner()).predict_views(
            [np.zeros((8, 8), np.uint8)], [8]
        )
