"""Corrective and legacy-split entry points must refuse before producing evidence."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.experiments import replay_corrective_kl, split_consistency, voi_cost_aware, voi_kl_margin


RUNNERS = [voi_kl_margin, voi_cost_aware]


def _run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    ledger = tmp_path / "ledger.csv"
    ledger.write_text("rows")
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text("rules")
    atomic_write_json(run / "protocol.json", {"gate_hardware_profile": "resident", "input_hashes": {
        "unified_ledger": "0" * 64, "protocol": sha256_file(protocol)}})
    atomic_write_json(run / "model_audit.json", {"input_sha256": "0" * 64})
    return run, ledger, protocol


@pytest.mark.parametrize("runner", [*RUNNERS, replay_corrective_kl])
def test_existing_output_is_never_overwritten(tmp_path, runner):
    output = tmp_path / "exists"
    output.mkdir()
    argv = ["--run", "r", "--ledger", "l", "--output", str(output)]
    if runner is replay_corrective_kl:
        argv += ["--experiment", "e"]
    with pytest.raises(FileExistsError):
        runner.main(argv)
    assert list(output.iterdir()) == []


@pytest.mark.parametrize("runner", RUNNERS)
def test_ledger_mismatch_refuses_before_creating_output(tmp_path, monkeypatch, runner):
    run, ledger, protocol = _run(tmp_path)
    monkeypatch.setattr(runner, "load_voi_policy", lambda *paths: SimpleNamespace())
    output = tmp_path / "new"
    argv = ["--run", str(run), "--ledger", str(ledger), "--output", str(output)]
    if runner is voi_cost_aware:
        argv += ["--protocol", str(protocol)]
    with pytest.raises(ValueError, match="ledger hash mismatch"):
        runner.main(argv)
    assert not output.exists()


def test_cost_aware_protocol_mismatch_refuses(tmp_path, monkeypatch):
    run, ledger, protocol = _run(tmp_path)
    monkeypatch.setattr(voi_cost_aware, "load_voi_policy", lambda *paths: SimpleNamespace())
    atomic_write_json(run / "model_audit.json", {"input_sha256": sha256_file(ledger)})
    protocol.write_text("changed")
    output = tmp_path / "new"
    with pytest.raises(ValueError, match="protocol hash mismatch"):
        voi_cost_aware.main(["--run", str(run), "--ledger", str(ledger), "--output", str(output),
                             "--protocol", str(protocol)])
    assert not output.exists()


def test_replay_ledger_mismatch_refuses(tmp_path):
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    (experiment / "protocol.json").write_text(json.dumps({"ledger_sha256": "0" * 64}))
    ledger = tmp_path / "ledger.csv"
    ledger.write_text("rows")
    output = tmp_path / "report.json"
    with pytest.raises(ValueError, match="replay ledger mismatch"):
        replay_corrective_kl.main(["--run", "r", "--experiment", str(experiment), "--ledger", str(ledger),
                                   "--output", str(output)])
    assert not output.exists()


def _identity_fixture(monkeypatch, paths):
    config = SimpleNamespace(manifest_path=lambda category, seed: f"{category}/{seed}")
    monkeypatch.setattr(split_consistency, "load_config", lambda path: config)
    monkeypatch.setattr(split_consistency, "load_manifest", lambda path: SimpleNamespace(
        test=[SimpleNamespace(path=path) for path in paths]))


def test_source_identity_keeps_recorded_rows_and_rebuilds_legacy_order(monkeypatch):
    _identity_fixture(monkeypatch, ["a.png", "b.png"])
    recorded = pd.DataFrame({"sample_index": [7], "sample_path": ["x"]})
    pd.testing.assert_frame_equal(split_consistency.restore_source_identity(recorded, "c"), recorded)
    legacy = pd.DataFrame({"category": ["c", "c"], "seed": [0, 0], "severity": [2, 2]})
    restored = split_consistency.restore_source_identity(legacy, "c")
    assert list(restored.sample_index) == [0, 1] and list(restored.sample_path) == ["a.png", "b.png"]


def test_source_identity_refuses_when_row_count_disagrees(monkeypatch):
    # Guessing here would assign outcomes to the wrong source and break split isolation.
    _identity_fixture(monkeypatch, ["a.png"])
    legacy = pd.DataFrame({"category": ["c", "c"], "seed": [0, 0], "severity": [2, 2]})
    with pytest.raises(ValueError, match="cannot reconstruct"):
        split_consistency.restore_source_identity(legacy, "c")
