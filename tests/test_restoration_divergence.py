from __future__ import annotations

import numpy as np
import pytest

from activevision.experiments.restoration_divergence import divergence_metrics


def test_divergence_metrics_are_zero_for_identity() -> None:
    image = np.full((8, 8, 3), 127, dtype=np.uint8)
    embedding = np.array([1.0, 2.0], dtype=np.float32)
    metrics = divergence_metrics(image, image.copy(), embedding, embedding.copy())
    assert metrics["pixel_mae"] == 0.0
    assert metrics["pixel_rmse"] == 0.0
    assert metrics["embedding_l2"] == 0.0
    assert metrics["embedding_cosine_distance"] == pytest.approx(0.0)


def test_divergence_metrics_detect_pixel_and_feature_change() -> None:
    original = np.zeros((8, 8, 3), dtype=np.uint8)
    restored = np.full((4, 4, 3), 255, dtype=np.uint8)
    metrics = divergence_metrics(
        original,
        restored,
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
    )
    assert metrics["pixel_mae"] == pytest.approx(1.0)
    assert metrics["pixel_rmse"] == pytest.approx(1.0)
    assert metrics["embedding_l2"] == pytest.approx(2**0.5)
    assert metrics["embedding_cosine_distance"] == pytest.approx(1.0)
