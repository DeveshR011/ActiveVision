import json

import numpy as np
import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.joint_policy import FrozenJointPolicy, select_joint_actions
from activevision.decision.model import TARGET_ONLY_COLUMNS
from activevision.experiments import voi_joint_lifecycle as lifecycle
from tests.test_voi_ranking import _ledger


def test_joint_rule_stop_zero_margin_and_harm_are_shared():
    rows = _ledger(groups=1)
    for scores, harms, expected in [([-2., .1], [0., .02], "STOP"),
            ([-2., .2], [0., .02], "RESOLUTION"), ([-2., .2], [0., .2], "STOP")]:
        assert select_joint_actions(rows, np.array(scores), np.array(harms), .1, .1).iloc[0].action_kind == expected


def test_fixed_policy_bound_counts_sources_not_repeated_states():
    rows = _ledger("calibration", groups=1000)
    selected = rows[rows.action_kind != "STOP"].copy()
    selected.harmful_probability = 0.
    baseline = rows[rows.action_kind == "STOP"].groupby("sample_id").expected_utility.mean()
    result = lifecycle.certify_metrics(selected, baseline)
    assert result["status"] == "CALIBRATION_PASS"
    repeated = lifecycle.certify_metrics(pd.concat([selected] * 3), baseline)
    for key in ("source_count", "harm_upper_bound", "active_harm_upper_bound", "gain"):
        assert result[key] == pytest.approx(repeated[key])
    small = selected.iloc[:10]
    assert lifecycle.certify_metrics(small, baseline.loc[small.sample_id])["status"] == "CALIBRATION_NO_GO"


def fixture_freeze(tmp_path, monkeypatch, eligible=True):
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    dev = _ledger()
    cal = _ledger("calibration", 1000)
    cal.sample_id = "fresh-" + cal.sample_id
    cal.harmful_probability = 0.
    ledger = tmp_path / "ledger.csv"
    ledger.write_text("fixture")
    monkeypatch.setattr(lifecycle, "verified_ledger", lambda path, split:
        ({"categories": {}}, dev if split == "development" else cal, ledger))
    chosen = {"margin": 0., "harm_cap": .1, "eligible": True} if eligible else None
    monkeypatch.setattr(lifecycle, "screen", lambda *args: {"chosen": chosen})
    original = lifecycle.RankerConfig
    monkeypatch.setattr(lifecycle, "RankerConfig", lambda *args: original(3, 1., max_iter=3))
    frozen = tmp_path / "frozen"
    result = lifecycle.freeze(plan, frozen)
    return frozen, result


def test_freeze_calibrate_infer_without_refit_or_rule_change(tmp_path, monkeypatch):
    frozen, result = fixture_freeze(tmp_path, monkeypatch)
    assert result == "DEVELOPMENT_POLICY_FROZEN"
    model, contract, audit = lifecycle.load_frozen(frozen)
    assert model.harm_bound.correction is None
    assert model.harm_threshold is None
    plan, binding = lifecycle.collection_binding(frozen)
    atomic_write_json(plan.parent / "joint_lifecycle_lock.json", binding)
    atomic_write_json(plan.parent / "calibration_lock.json", {
        "model_sha256": audit["model_sha256"], "plan_sha256": sha256_file(plan), "checkpoints": {}})
    monkeypatch.setattr(FrozenJointPolicy, "fit", lambda *args: pytest.fail("calibration must never fit"))
    output = tmp_path / "certified"
    verdict = lifecycle.calibrate(frozen, output)
    assert verdict["status"] == "CALIBRATION_PASS"
    assert sha256_file(output / "model.joblib") == audit["model_sha256"]
    policy = lifecycle.LoadedJointPolicy(output)
    candidates = _ledger(groups=1).drop(columns=list(TARGET_ONLY_COLUMNS), errors="ignore")
    assert policy.decide(candidates)["action_kind"] == model.select(candidates).iloc[0].action_kind
    with pytest.raises(ValueError, match="target-only"):
        policy.decide(_ledger(groups=1))
    verdict["status"] = "tampered"
    atomic_write_json(output / "verdict.json", verdict)
    with pytest.raises(ValueError, match="evidence mismatch"):
        lifecycle.LoadedJointPolicy(output)


def test_development_no_go_exports_no_model(tmp_path, monkeypatch):
    frozen, result = fixture_freeze(tmp_path, monkeypatch, eligible=False)
    assert result == "DEVELOPMENT_NO_GO"
    assert not (frozen / "model.joblib").exists()
    with pytest.raises(ValueError, match="did not pass"):
        lifecycle.load_frozen(frozen)
    with pytest.raises(FileExistsError):
        lifecycle.freeze(tmp_path / "plan.json", frozen)


def test_missing_collection_lock_fails_closed(tmp_path, monkeypatch):
    frozen, _ = fixture_freeze(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        lifecycle.calibrate(frozen, tmp_path / "release")
    assert not (tmp_path / "release").exists()


def test_collection_binds_rule_before_work_and_resumes_only_identically(tmp_path, monkeypatch):
    from activevision.experiments import visa_experiment
    frozen, _ = fixture_freeze(tmp_path, monkeypatch)
    calls = []

    def collect_locked(args):
        binding = json.loads((tmp_path / "joint_lifecycle_lock.json").read_text())
        assert binding["model_sha256"] == sha256_file(args.frozen_model)
        assert binding["calibration_rule"] == lifecycle.CALIBRATION_RULE
        calls.append(True)

    monkeypatch.setattr(visa_experiment, "collect_calibration_locked", collect_locked)
    lifecycle.collect(frozen)
    lifecycle.collect(frozen)
    assert calls == [True, True]
    lock = tmp_path / "joint_lifecycle_lock.json"
    data = json.loads(lock.read_text())
    data["model_sha256"] = "different"
    atomic_write_json(lock, data)
    with pytest.raises(ValueError, match="another rule"):
        lifecycle.collect(frozen)
    assert calls == [True, True]


def test_previously_exposed_calibration_cannot_be_relabelled_fresh(tmp_path, monkeypatch):
    frozen, _ = fixture_freeze(tmp_path, monkeypatch)
    (tmp_path / "calibration_lock.json").write_text("{}")
    with pytest.raises(ValueError, match="already exposed"):
        lifecycle.collect(frozen)
    assert not (tmp_path / "joint_lifecycle_lock.json").exists()


def test_frozen_bundle_tampering_rejected(tmp_path, monkeypatch):
    frozen, _ = fixture_freeze(tmp_path, monkeypatch)
    path = frozen / "selection.json"
    data = json.loads(path.read_text())
    data["chosen"]["margin"] = .5
    atomic_write_json(path, data)
    with pytest.raises(ValueError, match="hash mismatch"):
        lifecycle.load_frozen(frozen)


@pytest.mark.parametrize("args", [
    ["fit-freeze", "--plan", "missing", "--output", "missing"],
    ["collect", "--frozen", "missing"],
])
def test_cli_requires_explicit_authorization(args):
    with pytest.raises(SystemExit):
        lifecycle.main(args)
