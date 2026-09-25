import json
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.experiments.expand_calibration import _run
from activevision.rl.env import EnvConfig
from activevision.rl.inference import ViewPrediction


@pytest.mark.parametrize("phase", ["development", "calibration"])
def test_isolated_runner_only_reads_requested_outcome_split(tmp_path, monkeypatch, phase):
    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def load_state_dict(self, value):
            pass

    class Predictor(Model):
        def predict_view(self, image, resolution):
            return ViewPrediction(prob=.7, confidence=.7, embedding=np.array([1., 0.]))

    import activevision.models.classifier as classifier
    import activevision.rl.config as config_module
    import activevision.rl.inference as inference
    import activevision.data.mvtec as data_module
    monkeypatch.setattr(classifier, "BinaryClassifier", Model)
    monkeypatch.setattr(classifier, "ClassifierRunner", Model)
    monkeypatch.setattr(inference, "BatchedPredictor", Predictor)
    monkeypatch.setattr(config_module, "load_rl_config", lambda path: (
        SimpleNamespace(device="cpu", backbone="fake", batch_size=1, severities=[0], degrade_axis=None),
        EnvConfig(base_resolution=128, resolution_levels=(64, 128)), None))
    reads = []

    def image(path):
        reads.append(str(path))
        assert str(path) == phase  # No other split, especially confirmation, can be opened.
        return np.zeros((32, 32, 3), dtype=np.uint8)

    monkeypatch.setattr(data_module, "load_image", image)
    plan_path = tmp_path / "plan.json"
    atomic_write_json(plan_path, {"fixture": True})
    checkpoint = tmp_path / "baseline_fixture_s0.pt"
    torch.save({"state_dict": {}, "calibration": {"0": {"temperature": 1., "threshold": .5}}}, checkpoint)
    atomic_write_json(checkpoint.with_suffix(".json"), {
        "plan_sha256": sha256_file(plan_path), "checkpoint_sha256": sha256_file(checkpoint)})
    splits = {name: [{"path": name, "category": "fixture", "label": 0,
        "defect_type": "normal", "mask_path": None, "synthetic": False, "source_sha256": name}]
        for name in ("train", "val", "development", "calibration")}
    plan = {"config": "unused", "protocol": "configs/voi_protocol_v5.yaml", "categories": {"fixture": splits}}
    _run(Namespace(authorize_training=True, plan=plan_path), plan_verifier=lambda path: plan,
         outcome_splits=[phase], standalone=True)
    assert reads == [phase]
    assert (tmp_path / f"{phase}_ledger.csv").is_file()
    other = "calibration" if phase == "development" else "development"
    assert not (tmp_path / f"{other}_ledger.csv").exists()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["status"] == f"VISA_{phase.upper()}_READY"
    assert status["confirmation_evaluated"] is False
    assert status["calibration_outcomes_generated"] == (phase == "calibration")
