"""Cascade and A-E comparison runners: no test tuning, resumable only under one protocol."""

from contextlib import nullcontext
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.baselines import cascade as cascade_module
from activevision.calibration import IDENTITY
from activevision.data.degrade import AXES
from activevision.experiments import cascade_baseline, compare_baselines
from activevision.rl.env import EnvConfig
from activevision.rl.reward import RewardConfig


def _manifest():
    def split(name, count):
        return [SimpleNamespace(path=f"{name}/{i}", label=i % 2) for i in range(count)]
    return SimpleNamespace(val=split("val", 6), test=split("test", 8))


def _probs(count, width=2):
    return np.tile(np.linspace(0.1, 0.9, count)[:, None], (1, width))


def _config(tmp_path, seeds=(0,), categories=("a",)):
    output = tmp_path / "out"
    output.mkdir(exist_ok=True)
    for category in categories:
        for seed in seeds:
            (output / f"baseline_{category}_s{seed}.pt").write_bytes(b"checkpoint")
            (output / f"manifest_{category}_s{seed}.json").write_text("manifest")
    return SimpleNamespace(output_dir=output, seeds=list(seeds), severities=[0, 2], seed=0, image_size=128, batch_size=2,
        degrade_axis="blur", num_workers=0, device="cpu", extra={}, categories=list(categories), categories_on_disk=lambda: list(categories),
        manifest_path=lambda category, seed: output / f"manifest_{category}_s{seed}.json",
        checkpoint_path=lambda category, seed: output / f"baseline_{category}_s{seed}.pt")


def _patch_model_loading(monkeypatch, module):
    monkeypatch.setattr(module, "load_manifest", lambda path: _manifest())
    monkeypatch.setattr(module.torch, "load", lambda *args, **kwargs: {"backbone": "b", "state_dict": {},
        "calibration": {"0": "cal-0", "2": "cal-2"}})
    monkeypatch.setattr(module, "BinaryClassifier", lambda backbone, pretrained: SimpleNamespace(load_state_dict=lambda state: None))
    monkeypatch.setattr(module, "set_seed", lambda seed: None)
    monkeypatch.setattr(module, "vram_report", lambda label: nullcontext())
    monkeypatch.setattr(module, "experiment_provenance", lambda *args, **kwargs: {"fixture": True})


class FakeRunner:
    def __init__(self, model=None, device=None):
        self.loaders = []

    def warmup(self, *args):
        pass

    def predict_loader(self, loader):
        self.loaders.append(loader)
        return None, SimpleNamespace(prob=np.linspace(0.1, 0.9, len(loader.samples))), None


def _patch_loaders(monkeypatch, module):
    monkeypatch.setattr(module, "MVTecDataset", lambda samples, **kwargs: SimpleNamespace(samples=samples, **kwargs))
    monkeypatch.setattr(module, "DataLoader", lambda dataset, **kwargs: dataset)


def _spy(monkeypatch, module, name, calls):
    real = getattr(module, name)

    def wrapper(*args, **kwargs):
        calls.setdefault(name, []).append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapper)


# --- cascade_baseline ---------------------------------------------------------


def test_stage_probabilities_runs_one_column_per_resolution_at_the_severity(tmp_path, monkeypatch):
    _patch_loaders(monkeypatch, cascade_baseline)
    runner = FakeRunner()
    samples = _manifest().val
    probs, labels = cascade_baseline.stage_probabilities(runner, samples, _config(tmp_path), (64, 128), 2)
    assert probs.shape == (6, 2) and labels.tolist() == [s.label for s in samples]
    assert [loader.image_size for loader in runner.loaders] == [64, 128]
    assert all(loader.degrade_severity == 2 and loader.degrade_axis == "blur" for loader in runner.loaders)


def test_cascade_tunes_on_validation_and_scores_only_on_test(tmp_path, monkeypatch):
    _patch_model_loading(monkeypatch, cascade_baseline)
    monkeypatch.setattr(cascade_baseline, "ClassifierRunner", FakeRunner)
    monkeypatch.setattr(cascade_baseline.Calibration, "from_dict", lambda data: IDENTITY)
    val_probs, test_probs = _probs(6), _probs(8)

    def stage_probabilities(runner, samples, config, resolutions, severity):
        return (val_probs if len(samples) == 6 else test_probs), np.array([s.label for s in samples])

    monkeypatch.setattr(cascade_baseline, "stage_probabilities", stage_probabilities)
    calls = {}
    for name in ("tune_thresholds", "pareto_frontier", "run_cascade"):
        _spy(monkeypatch, cascade_baseline, name, calls)
    frame = cascade_baseline.run_category(_config(tmp_path), "a", (64, 128), 0)
    assert all(probs is val_probs for probs in calls["tune_thresholds"] + calls["pareto_frontier"])
    assert all(probs is test_probs for probs in calls["run_cascade"])
    assert (frame["kind"] == "operating_point").sum() == 2 and (frame["kind"] == "pareto").sum() > 0
    assert set(frame["severity"]) == {0, 2} and frame["cost_weight"].iloc[0] == 0.05


def test_cascade_reads_the_calibration_for_each_severity(tmp_path, monkeypatch):
    _patch_model_loading(monkeypatch, cascade_baseline)
    monkeypatch.setattr(cascade_baseline, "ClassifierRunner", FakeRunner)
    seen = []
    monkeypatch.setattr(cascade_baseline.Calibration, "from_dict", lambda data: seen.append(data) or IDENTITY)
    monkeypatch.setattr(cascade_baseline, "stage_probabilities", lambda runner, samples, *rest: (_probs(len(samples)), np.array([s.label for s in samples])))
    cascade_baseline.run_category(_config(tmp_path), "a", (64, 128), 0)
    assert seen == ["cal-0", "cal-2"]


@pytest.fixture
def cascade_main(tmp_path, monkeypatch):
    config = _config(tmp_path)
    config_file = tmp_path / "config.yaml"
    config_file.write_text("config: 1")
    _patch_model_loading(monkeypatch, cascade_baseline)
    monkeypatch.setattr(cascade_baseline, "load_config", lambda path: config)
    runs = []

    def run_category(config, category, resolutions, seed):
        runs.append((category, seed))
        return pd.DataFrame([{"category": category, "seed": seed, "severity": 0, "kind": kind, "accuracy": accuracy,
                              "macro_f1": accuracy, "mean_cost": 0.5} for kind, accuracy in (("operating_point", 0.8), ("pareto", 0.1))])

    monkeypatch.setattr(cascade_baseline, "run_category", run_category)
    return SimpleNamespace(config=config, file=config_file, runs=runs, argv=["--config", str(config_file), "--resolutions", "64", "128"])


def test_cascade_refuses_descending_resolutions(cascade_main):
    assert cascade_baseline.main(["--config", str(cascade_main.file), "--resolutions", "128", "64"]) == 1
    assert cascade_main.runs == []


def test_cascade_without_checkpoints_stops_without_results(cascade_main):
    cascade_main.config.checkpoint_path("a", 0).unlink()
    assert cascade_baseline.main(cascade_main.argv) == 1
    assert not (cascade_main.config.output_dir / "cascade_baseline.csv").exists()


def test_cascade_summary_uses_only_the_operating_point(cascade_main):
    assert cascade_baseline.main(cascade_main.argv) == 0
    summary = json.loads((cascade_main.config.output_dir / "cascade_summary.json").read_text())
    assert summary["mean_accuracy"] == pytest.approx(0.8) and summary["resolutions"] == [64, 128]


def test_cascade_resumes_only_under_the_same_protocol(cascade_main):
    cascade_baseline.main(cascade_main.argv)
    cascade_baseline.main(cascade_main.argv)
    assert len(cascade_main.runs) == 1
    cascade_main.file.write_text("config: 2")
    cascade_baseline.main(cascade_main.argv)
    assert len(cascade_main.runs) == 2
    table = pd.read_csv(cascade_main.config.output_dir / "cascade_baseline.csv")
    assert table["protocol_hash"].nunique() == 1


def test_cascade_rejects_results_written_before_protocol_hashes(cascade_main):
    pd.DataFrame([{"category": "a", "seed": 0, "kind": "operating_point", "accuracy": 1.0}]).to_csv(
        cascade_main.config.output_dir / "cascade_baseline.csv", index=False)
    cascade_baseline.main(cascade_main.argv)
    assert cascade_main.runs == [("a", 0)]


# --- compare_baselines --------------------------------------------------------


def _env_config():
    return EnvConfig(base_resolution=64, resolution_levels=(32, 64), zoom_levels=(0.5,), min_crop_size=8,
        reward=RewardConfig(cost_weight=0.1), compute_budget=650.0, target_risk=0.2, human_review_cost=0.4,
        hardware_profile="swapped", restoration_initial_state_only=True, consistency_seeds=(0, 1), consistency_threshold=0.5)


def test_env_pins_the_requested_axis_and_severity(monkeypatch):
    monkeypatch.setattr(compare_baselines, "InspectionEnv", lambda samples, predictor, variant: variant)
    variant = compare_baselines._env(_manifest(), None, _env_config(), "noise", 3)
    assert variant.degrade_axis == "noise" and variant.degrade_severity == 3


@pytest.mark.xfail(strict=True, reason="_env rebuilds EnvConfig field by field and drops budget, risk, review, "
                   "hardware, restorer and consistency settings, despite the module's matching-environment claim")
def test_env_keeps_every_other_setting_of_the_agent_environment(monkeypatch):
    monkeypatch.setattr(compare_baselines, "InspectionEnv", lambda samples, predictor, variant: variant)
    original = _env_config()
    variant = compare_baselines._env(_manifest(), None, original, "noise", 3)
    assert variant == dataclasses.replace(original, degrade_axis="noise", degrade_severity=3)


@pytest.fixture
def cell(tmp_path, monkeypatch):
    _patch_loaders(monkeypatch, compare_baselines)
    monkeypatch.setattr(compare_baselines, "LocalPredictor", lambda runner, calibration: "predictor")
    monkeypatch.setattr(compare_baselines, "InspectionEnv", lambda samples, predictor, variant: variant)
    environments = []
    labels = np.array([i % 2 for i in range(8)])

    def run_policy(env, policy):
        environments.append(env)
        report = compare_baselines.evaluate(labels, np.linspace(0.1, 0.9, 8))
        return SimpleNamespace(report=report, mean_cost=0.25, mean_steps=2.0, mean_pixel_fraction=0.5)

    monkeypatch.setattr(compare_baselines, "run_policy", run_policy)
    calls = {}
    _spy(monkeypatch, compare_baselines, "tune_thresholds", calls)
    _spy(monkeypatch, compare_baselines, "run_cascade", calls)
    runner = FakeRunner()
    rows = compare_baselines.run_cell(_config(tmp_path), _env_config(), "a", "noise", 2, runner, IDENTITY, _manifest(), 5)
    return SimpleNamespace(rows=rows, environments=environments, calls=calls, runner=runner)


def test_cell_reports_all_five_baselines_with_their_identity(cell):
    by_method = {row["method"]: row for row in cell.rows}
    assert list(by_method) == ["A (full image)", "B (fixed resolution)", "C (random)", "D (confidence heuristic)", "E (tuned cascade)"]
    assert all((row["category"], row["seed"], row["axis"], row["severity"]) == ("a", 5, "noise", 2) for row in cell.rows)
    assert by_method["A (full image)"]["mean_cost"] == 1.0 and by_method["A (full image)"]["mean_steps"] == 0.0
    assert by_method["C (random)"]["mean_cost"] == 0.25
    assert np.isnan(by_method["E (tuned cascade)"]["mean_pixel_fraction"])


def test_cell_applies_the_axis_to_every_dataset_and_policy_environment(cell):
    assert len(cell.environments) == 3
    assert all(env.degrade_axis == "noise" and env.degrade_severity == 2 for env in cell.environments)
    assert all(loader.degrade_axis == "noise" and loader.degrade_severity == 2 for loader in cell.runner.loaders)


def test_cell_tunes_the_cascade_on_validation_and_scores_on_test(cell):
    assert [probs.shape[0] for probs in cell.calls["tune_thresholds"]] == [6]
    assert [probs.shape[0] for probs in cell.calls["run_cascade"]] == [8]


def test_cascade_stages_cost_what_the_cascade_module_says(cell):
    assert cascade_module.stage_costs((64, 96, 128), 128)[-1] == 1.0
    assert {loader.image_size for loader in cell.runner.loaders} == {64, 96, 128}


@pytest.fixture
def compare_main(tmp_path, monkeypatch):
    config = _config(tmp_path, seeds=(0, 1))
    config_file = tmp_path / "config.yaml"
    config_file.write_text("config: 1")
    _patch_model_loading(monkeypatch, compare_baselines)
    monkeypatch.setattr(compare_baselines, "ClassifierRunner", FakeRunner)
    monkeypatch.setattr(compare_baselines, "load_rl_config", lambda path: (config, None, None))
    monkeypatch.setattr(compare_baselines.Calibration, "from_dict", lambda data: data)
    runs = []

    def run_cell(config, env_config, category, axis, severity, runner, calibration, manifest, seed):
        runs.append((seed, category, axis, severity, calibration))
        return [{"category": category, "seed": seed, "axis": axis, "severity": severity, "method": method, "accuracy": accuracy,
                 "macro_f1": accuracy, "auroc": accuracy, "mean_cost": 0.5, "mean_steps": 1.0, "mean_pixel_fraction": float("nan")}
                for method, accuracy in (("A (full image)", 0.9), ("C (random)", 0.5))]

    monkeypatch.setattr(compare_baselines, "run_cell", run_cell)
    return SimpleNamespace(config=config, file=config_file, runs=runs, argv=["--config", str(config_file), "--axes", "noise"])


def test_compare_rejects_unknown_axes(compare_main):
    assert compare_baselines.main([*compare_main.argv, "fog"]) == 1
    assert compare_main.runs == []


def test_compare_without_trained_baselines_stops(compare_main):
    compare_main.config.categories_on_disk = lambda: []
    assert compare_baselines.main(compare_main.argv) == 1
    assert not (compare_main.config.output_dir / "compare_baselines.csv").exists()


def test_compare_defaults_to_every_axis(compare_main):
    compare_baselines.main(["--config", str(compare_main.file), "--severities", "0"])
    assert {run[2] for run in compare_main.runs} == set(AXES)


def test_compare_runs_every_seed_and_severity_with_its_calibration(compare_main, capsys):
    assert compare_baselines.main(compare_main.argv) == 0
    assert [(run[0], run[3], run[4]) for run in compare_main.runs] == [(0, 0, "cal-0"), (0, 2, "cal-2"), (1, 0, "cal-0"), (1, 2, "cal-2")]
    assert (compare_main.config.output_dir / "compare_baselines_by_seed.csv").exists()
    assert "methods above the floor: ['A (full image)']" in capsys.readouterr().out


def test_compare_resumes_only_under_the_same_protocol(compare_main):
    compare_baselines.main(compare_main.argv)
    first = len(compare_main.runs)
    assert compare_baselines.main(compare_main.argv) == 0
    assert len(compare_main.runs) == first
    compare_main.file.write_text("config: 2")
    compare_baselines.main(compare_main.argv)
    assert len(compare_main.runs) == 2 * first
    assert pd.read_csv(compare_main.config.output_dir / "compare_baselines.csv")["protocol_hash"].nunique() == 1
