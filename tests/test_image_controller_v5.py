import numpy as np
import pytest

from activevision.decision.image_controller import inspect_image
from activevision.decision.model import TARGET_ONLY_COLUMNS
from activevision.decision.protocol import load_voi_protocol
from activevision.rl.env import EnvConfig
from activevision.rl.inference import ViewPrediction
from pathlib import Path


class SpyPredictor:
    def __init__(self):
        self.calls = []

    def predict_view(self, image, resolution):
        self.calls.append((image.copy(), resolution))
        return ViewPrediction(prob=.7, confidence=.7, embedding=np.ones(2))


class SelectAction:
    def __init__(self, action):
        self.action = action

    def decide(self, candidates):
        assert not set(candidates) & TARGET_ONLY_COLUMNS
        assert candidates.before_prob.nunique() == 1
        assert candidates.before_prob.iloc[0] == .7
        return {"action_key": self.action}


@pytest.mark.parametrize("action", ["stop", "resolution:96", "crop:0"])
def test_observe_select_execute_does_not_evaluate_unselected_actions(action):
    image = np.arange(128 * 128 * 3, dtype=np.uint8).reshape(128, 128, 3)
    original = image.copy()
    predictor = SpyPredictor()
    env = EnvConfig(base_resolution=96, resolution_levels=(64, 96), min_crop_size=8)
    result, view = inspect_image(image, predictor, SelectAction(action), env,
        load_voi_protocol(Path("configs/voi_protocol_v5.yaml")), category="demo")
    assert len(predictor.calls) == (1 if action == "stop" else 2)
    assert result["classifier_calls"] == len(predictor.calls)
    assert result["cost"]["total"] == result["cost"]["initial_observation"] + result["cost"]["selected_action"]
    if action.startswith("crop"):
        crop = result["crop"]
        np.testing.assert_array_equal(view, image[crop["top"]:crop["top"]+crop["height"], crop["left"]:crop["left"]+crop["width"]])
    if action != "stop":
        np.testing.assert_array_equal(predictor.calls[1][0], view)
        assert predictor.calls[1][1] == result["resolution"]
    np.testing.assert_array_equal(image, original)


def test_unknown_action_is_rejected_before_execution():
    predictor = SpyPredictor()
    with pytest.raises(ValueError, match="outside"):
        inspect_image(np.zeros((64, 64, 3), dtype=np.uint8), predictor, SelectAction("fake"),
            EnvConfig(), load_voi_protocol(Path("configs/voi_protocol_v5.yaml")), category="demo")
    assert len(predictor.calls) == 1
