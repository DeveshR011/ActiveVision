"""The PPO gate's input binding: every refusal must fire before any verdict is written."""

import json

import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.experiments import evaluate_voi_gate as gate


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "load_voi_protocol", lambda path: type("Protocol", (), {
        "target_risk": .1, "gate_hardware_profile": "resident", "cost_weight": .1, "go_no_go": {}})())
    monkeypatch.setattr(gate, "load_rl_config", lambda path: (None, type("Env", (), {
        "start_resolution": 96, "base_resolution": 224})(), None))
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text("rules")
    ledger = tmp_path / "ledger.csv"
    ledger.write_text("rows")
    model = tmp_path / "model.joblib"
    model.write_bytes(b"model")
    paths = {name: tmp_path / f"{name}.json" for name in ("summary", "frozen", "risk", "cascade", "oracle")}
    metrics = {"hardware_profiles": {"resident": {"test": {"mean_stop_correct": .5, "gain_over_stop": .1}}},
               "category_heldout_hardware_profiles": {"resident": []}}
    bound = {"ledger": sha256_file(ledger), "protocol": sha256_file(protocol)}
    values = {"summary": {"status": "VOI_MODEL_FITTED_AND_EVALUATED", "input_sha256": sha256_file(ledger),
                          "model_output": str(model), "model_sha256": sha256_file(model), "metrics": metrics},
              "frozen": {"status": "VOI_PROTOCOL_FROZEN_TRAINING_NOT_STARTED",
                         "input_hashes": {"protocol": sha256_file(protocol), "unified_ledger": sha256_file(ledger)}},
              "risk": {"selections": []},
              "cascade": {"status": "PAIRED_CASCADE_EVALUATED", "population": "frozen_voi_test_sources",
                          "input_hashes": bound, "cost_weight": .1, "objective": .5},
              "oracle": {"status": "SEQUENTIAL_ORACLE_EVALUATED", "population": "frozen_voi_test_sources",
                         "input_hashes": bound, "sequential_objective": .9}}
    for name, value in values.items():
        atomic_write_json(paths[name], value)
    output = tmp_path / "verdict.json"
    argv = ["--protocol", str(protocol), "--frozen-protocol", str(paths["frozen"]),
            "--model-summary", str(paths["summary"]), "--ledger", str(ledger), "--cascade", str(paths["cascade"]),
            "--risk", str(paths["risk"]), "--sequential-oracle", str(paths["oracle"]), "--output", str(output),
            "--attempt-registry", str(tmp_path / "attempts.json")]
    return {"argv": argv, "paths": paths, "output": output, "model": model, "values": values}


def _rules(monkeypatch, research, deployment):
    seen = {}
    monkeypatch.setattr(gate, "experiment_provenance", lambda *args, **kwargs: {})
    monkeypatch.setattr(gate, "evaluate_go_no_go", lambda **kwargs: (seen.update(kwargs), []))
    monkeypatch.setattr(gate, "authorization_verdicts", lambda checks: (research, deployment))
    return seen


@pytest.mark.parametrize("name,changes,message", [
    ("summary", {"status": "AUDIT_ONLY"}, "fitted-and-evaluated"),
    ("summary", {"input_sha256": "0" * 64}, "frozen protocol hashes"),
    ("summary", {"model_sha256": "0" * 64}, "summary hash"),
    ("summary", {"model_output": "missing.joblib"}, "summary hash"),
    ("frozen", {"status": "DRAFT"}, "frozen protocol hashes"),
    ("frozen", {"input_hashes": {}}, "frozen protocol hashes"),
    ("oracle", {"population": "other"}, "sequential oracle"),
    ("oracle", {"input_hashes": {}}, "sequential oracle"),
    ("cascade", {"status": "DRAFT"}, "paired cascade"),
    ("cascade", {"cost_weight": .2}, "paired cascade"),
    ("cascade", {"input_hashes": {}}, "paired cascade")])
def test_mismatched_input_refuses_before_any_verdict(inputs, name, changes, message):
    atomic_write_json(inputs["paths"][name], inputs["values"][name] | changes)
    with pytest.raises(ValueError, match=message):
        gate.main(inputs["argv"])
    assert not inputs["output"].exists()


def test_changed_model_bytes_refuse(inputs):
    inputs["model"].write_bytes(b"swapped")
    with pytest.raises(ValueError, match="summary hash"):
        gate.main(inputs["argv"])
    assert not inputs["output"].exists()


@pytest.mark.parametrize("research,deployment,status,code", [
    (False, False, "RESEARCH_NO_GO", 2),
    (True, False, "RESEARCH_GO_DEPLOYMENT_BLOCKED", 0),
    (True, True, "RESEARCH_AND_DEPLOYMENT_GO", 0)])
def test_verdict_exit_code_and_attempt_registry(inputs, monkeypatch, research, deployment, status, code):
    _rules(monkeypatch, research, deployment)
    assert gate.main(inputs["argv"]) == code
    verdict = json.loads(inputs["output"].read_text())
    assert verdict["status"] == status and verdict["ppo_authorized"] is research
    assert verdict["deployment_authorized"] is deployment and verdict["training_performed"] is False
    assert verdict["evaluation_context"] == "confirmatory" and verdict["attempt_index"] == 1
    # An identical rerun is one attempt; a different model on this population is not confirmatory.
    assert gate.main(inputs["argv"]) == code
    assert json.loads(inputs["output"].read_text())["attempt_index"] == 1
    inputs["model"].write_bytes(b"refit")
    atomic_write_json(inputs["paths"]["summary"],
                      inputs["values"]["summary"] | {"model_sha256": sha256_file(inputs["model"])})
    assert gate.main(inputs["argv"]) == code
    second = json.loads(inputs["output"].read_text())
    assert (second["evaluation_context"], second["publication_confirmatory"], second["attempt_index"]) == ("corrective", False, 2)


def test_missing_oracle_reaches_rules_as_no_gain(inputs, monkeypatch):
    seen = _rules(monkeypatch, False, False)
    inputs["paths"]["oracle"].unlink()
    assert gate.main(inputs["argv"]) == 2
    assert seen["sequential_oracle_gain"] is None
    assert json.loads(inputs["output"].read_text())["input_hashes"]["sequential_oracle"] is None
