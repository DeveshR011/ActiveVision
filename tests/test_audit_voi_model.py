"""The VOI audit CLI fits only when authorized, and only on the permitted splits."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from activevision.artifacts import sha256_file
from activevision.decision.model import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from activevision.experiments import audit_voi_model as audit


def _table():
    rows = []
    for category in ("a", "b"):
        for split in ("development", "calibration", "test"):
            for seed in (0, 1):
                for profile in ("resident", "swapped"):
                    row = {name: 1.0 for name in NUMERIC_FEATURES}
                    row.update({name: "x" for name in CATEGORICAL_FEATURES})
                    row.update(category=category, hardware_profile=profile, protocol_split=split, split_seed=seed,
                               sample_id=f"{category}-{split}-{seed}", expected_utility=0.5, harmful_probability=0.0)
                    rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def paths(tmp_path):
    ledger = tmp_path / "ledger.csv"
    _table().to_csv(ledger, index=False)
    return SimpleNamespace(ledger=ledger, output=tmp_path / "audit.json", model=tmp_path / "model.joblib")


def _argv(paths, *extra):
    return ["--input", str(paths.ledger), "--output", str(paths.output), "--model-output", str(paths.model), *extra]


class RecordingEstimator:
    utility_estimator = SimpleNamespace()
    harm_estimator = SimpleNamespace()
    fits = []

    def fit(self, features, utility, harm):
        type(self).fits.append(features)


@pytest.fixture
def stubbed_fit(monkeypatch):
    gates = []
    evaluated = []
    RecordingEstimator.fits = []
    monkeypatch.setattr(audit, "build_voi_estimator", RecordingEstimator)

    def calibrate(table, estimator, max_harmful_action_rate):
        gates.append(table)
        return SimpleNamespace(threshold=0.1)

    def evaluate(table, estimator):
        evaluated.append(table)
        return {"rows": len(table)}

    monkeypatch.setattr(audit, "calibrate_harm_threshold", calibrate)
    monkeypatch.setattr(audit, "evaluate_estimator", evaluate)
    return SimpleNamespace(gates=gates, evaluated=evaluated)


@pytest.mark.parametrize("extra", [["--fit"], ["--authorize-training"]])
def test_fit_and_authorization_must_be_passed_together(paths, extra):
    with pytest.raises(SystemExit):
        audit.main(_argv(paths, *extra))
    assert not paths.output.exists() and not paths.model.exists()


def test_audit_mode_fits_nothing_and_binds_the_input(paths):
    assert audit.main(_argv(paths)) == 0
    result = json.loads(paths.output.read_text())
    assert result["status"] == "VOI_CONTRACT_READY_NOT_FITTED" and result["training_performed"] is False
    assert result["input_sha256"] == sha256_file(paths.ledger)
    assert result["metrics"] == {} and result["model_output"] is None and result["model_sha256"] is None
    assert "expected_utility" in result["target_only_columns"]
    assert not paths.model.exists()


def test_source_in_two_splits_refuses_before_writing(paths):
    table = pd.read_csv(paths.ledger)
    table.loc[table["protocol_split"] == "test", "sample_id"] = "a-development-0"
    table.to_csv(paths.ledger, index=False)
    with pytest.raises(ValueError, match="leakage"):
        audit.main(_argv(paths))
    assert not paths.output.exists()


def test_fit_trains_on_development_and_gates_on_gate_profile_calibration(paths, stubbed_fit):
    assert audit.main(_argv(paths, "--fit", "--authorize-training")) == 0
    first_fit, first_gate = RecordingEstimator.fits[0], stubbed_fit.gates[0]
    table = _table()
    assert len(first_fit) == (table["protocol_split"] == "development").sum()
    assert set(first_gate["protocol_split"]) == {"calibration"} and set(first_gate["hardware_profile"]) == {"resident"}
    assert all(set(gate["protocol_split"]) == {"calibration"} for gate in stubbed_fit.gates)
    result = json.loads(paths.output.read_text())
    assert result["status"] == "VOI_MODEL_FITTED_AND_EVALUATED" and result["training_performed"] is True
    assert result["model_sha256"] == sha256_file(paths.model)


def test_heldout_folds_exclude_the_held_out_value_from_fit_and_gate(paths, stubbed_fit):
    audit.main(_argv(paths, "--fit", "--authorize-training"))
    # After the main fit, folds run in order: categories a, b, then seeds 0, 1.
    fits, gates = RecordingEstimator.fits[1:], stubbed_fit.gates[1:]
    assert [set(frame["category"]) for frame in fits[:2]] == [{"b"}, {"a"}]
    assert [set(frame["category"]) for frame in gates[:2]] == [{"b"}, {"a"}]
    assert [set(frame["split_seed"]) for frame in gates[2:]] == [{1}, {0}]
    result = json.loads(paths.output.read_text())
    assert set(result["metrics"]["category_heldout"]) == {"a", "b"} and set(result["metrics"]["seed_heldout"]) == {"0", "1"}
    assert set(result["metrics"]["category_heldout_hardware_profiles"]["swapped"]) == {"a", "b"}
    assert all(set(frame["protocol_split"]) <= {"calibration", "test"} for frame in stubbed_fit.evaluated)


def test_failed_gate_leaves_no_model_or_report(paths, stubbed_fit, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("no threshold")

    monkeypatch.setattr(audit, "calibrate_harm_threshold", fail)
    with pytest.raises(ValueError, match="no threshold"):
        audit.main(_argv(paths, "--fit", "--authorize-training"))
    assert not paths.output.exists() and not paths.model.exists()
