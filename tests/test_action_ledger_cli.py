"""The action-ledger runner: validation only, resumable only under the same protocol."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.artifacts import sha256_file
from activevision.data.splits import Sample
from activevision.experiments import action_ledger
from activevision.rl.env import EnvConfig
from activevision.rl.inference import ViewPrediction
from activevision.rl.reward import RewardConfig


def _samples(split, count):
    return [Sample(path=f"{split}/{i}.png", mask_path=None, label=i % 2, defect_type="good", category="a")
            for i in range(count)]


class FakePredictor:
    embedding_dim = 2
    built = []

    def __init__(self, runner, max_batch, calibration):
        type(self).built.append(calibration)

    def predict_view(self, view, resolution):
        return ViewPrediction(prob=0.8, confidence=0.8, embedding=np.array([0.8, 0.0], dtype=np.float32))


@pytest.fixture
def world(tmp_path, monkeypatch):
    output = tmp_path / "out"
    output.mkdir()
    config_file = tmp_path / "config.yaml"
    config_file.write_text("config: 1")

    def artifact(name):
        path = output / name
        path.write_bytes(name.encode())
        return path

    config = SimpleNamespace(output_dir=output, device="cpu", batch_size=2, degrade_axis="blur", seeds=[0], severities=[0, 2],
        categories_on_disk=lambda: ["a"], manifest_path=lambda category, seed: artifact(f"manifest_{category}_{seed}.json"),
        checkpoint_path=lambda category, seed: artifact(f"baseline_{category}_{seed}.pt"))
    env = EnvConfig(base_resolution=64, resolution_levels=(32, 64), zoom_levels=(0.5,), min_crop_size=8,
                    reward=RewardConfig(cost_weight=0.1))
    degraded = []
    FakePredictor.built = []
    monkeypatch.setattr(action_ledger, "load_rl_config", lambda path: (config, env, None))
    monkeypatch.setattr(action_ledger, "load_manifest", lambda path: SimpleNamespace(val=_samples("val", 4), test=_samples("test", 4)))
    monkeypatch.setattr(action_ledger.torch, "load", lambda *args, **kwargs: {"backbone": "b", "state_dict": {},
        "calibration": {"0": "calibration-0", "2": "calibration-2"}})
    monkeypatch.setattr(action_ledger, "BinaryClassifier", lambda backbone, pretrained: SimpleNamespace(load_state_dict=lambda state: None))
    monkeypatch.setattr(action_ledger, "ClassifierRunner", lambda model, device: "runner")
    monkeypatch.setattr(action_ledger, "BatchedPredictor", FakePredictor)
    monkeypatch.setattr(action_ledger.Calibration, "from_dict", lambda data: data)
    monkeypatch.setattr(action_ledger, "load_image", lambda path: np.zeros((64, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(action_ledger, "resolution_scale", lambda side, base: 1.0)

    def degrade(image, axis, severity, seed, scale):
        degraded.append((axis, severity, seed))
        return image

    monkeypatch.setattr(action_ledger, "degrade", degrade)
    monkeypatch.setattr(action_ledger, "experiment_provenance", lambda *args, **kwargs: {"fixture": True})
    return SimpleNamespace(config=config, output=output, argv=["--config", str(config_file)], config_file=config_file, degraded=degraded)


def _ledger(world):
    return pd.read_csv(world.output / "action_ledger.csv")


def test_indices_keep_order_and_stay_in_range():
    assert action_ledger._indices(4, None) == [0, 1, 2, 3]
    assert action_ledger._indices(4, 9) == [0, 1, 2, 3]
    assert action_ledger._indices(10, 4) == [0, 2, 5, 7]


def test_protocol_hash_changes_with_config_and_scope(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text("a")
    first = action_ledger._protocol_hash(config, None)
    assert first != action_ledger._protocol_hash(config, 3)
    config.write_text("b")
    assert first != action_ledger._protocol_hash(config, None)


def test_non_positive_image_limit_is_rejected(world):
    with pytest.raises(SystemExit):
        action_ledger.main([*world.argv, "--max-images", "0"])


def test_ledger_reads_only_validation_sources_for_every_severity(world):
    assert action_ledger.main(world.argv) == 0
    table = _ledger(world)
    assert set(table["sample_path"]) == {f"val/{i}.png" for i in range(4)}
    assert set(table["severity"]) == {0, 2} and table["protocol_hash"].nunique() == 1
    summary = json.loads((world.output / "action_ledger.json").read_text())
    assert summary["scope"] == "validation_initial_state_actions" and summary["samples"] == 8
    assert summary["rows"] == len(table)
    assert summary["artifact_hashes"][0]["checkpoint_sha256"] == sha256_file(world.config.checkpoint_path("a", 0))


def test_degradation_applies_above_severity_zero_with_a_per_image_seed(world):
    action_ledger.main([*world.argv, "--seeds", "3"])
    assert world.degraded == [("blur", 2, 3 + index) for index in range(4)]


def test_each_severity_uses_its_own_checkpoint_calibration(world):
    action_ledger.main(world.argv)
    assert FakePredictor.built == ["calibration-0", "calibration-2"]


def test_identical_rerun_resumes_every_block(world):
    action_ledger.main(world.argv)
    first = _ledger(world)
    FakePredictor.built = []
    action_ledger.main(world.argv)
    assert FakePredictor.built == []
    pd.testing.assert_frame_equal(first, _ledger(world))


@pytest.mark.parametrize("change", [["--force"], ["--max-images", "2"]])
def test_force_or_a_changed_protocol_recomputes_blocks(world, change):
    action_ledger.main(world.argv)
    FakePredictor.built = []
    action_ledger.main([*world.argv, *change])
    assert len(FakePredictor.built) == 2


def test_changed_config_never_reuses_old_blocks(world):
    action_ledger.main(world.argv)
    FakePredictor.built = []
    world.config_file.write_text("config: 2")
    action_ledger.main(world.argv)
    assert len(FakePredictor.built) == 2


def test_block_without_its_completion_marker_is_recomputed(world):
    action_ledger.main(world.argv)
    (world.output / "action_ledger_blocks" / "a_s0_sev2.json").unlink()
    FakePredictor.built = []
    action_ledger.main(world.argv)
    assert FakePredictor.built == ["calibration-2"]


def test_ledger_holds_only_the_requested_scope_when_older_blocks_exist(world):
    action_ledger.main([*world.argv, "--seeds", "0", "1"])
    assert set(_ledger(world)["split_seed"]) == {0, 1}
    action_ledger.main([*world.argv, "--seeds", "1"])
    assert set(_ledger(world)["split_seed"]) == {1}
