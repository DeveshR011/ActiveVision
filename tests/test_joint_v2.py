import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json
from activevision.decision.joint_policy import select_joint_actions
from activevision.decision.joint_policy_v2 import PenalisedJointPolicy, select_penalised_actions
from activevision.experiments import voi_joint_v2 as v2
from tests.test_voi_ranking import _ledger


def _two_actions(groups=1):
    rows = _ledger(groups=groups)
    crop = rows[rows.action_kind != "STOP"].assign(action_kind="CROP", action_key="crop:0")
    return pd.concat([rows, crop], ignore_index=True).sort_values(["sample_index", "action_key"],
        ignore_index=True)


def _design(tmp_path, **overrides):
    design = json.loads(Path("configs/voi_joint_v2.json").read_text())
    design.update({"ranker": {"max_leaf_nodes": 3, "l2_regularization": 1., "max_iter": 3},
        "development_folds": 3, "guard_folds": 3, "bootstrap_draws": 1000, "projection_sizes": [1500],
        "utility_margins": [0., .1], "predicted_harm_caps": [.05], "harm_penalties": [0., 1.],
        "action_sets": {"all": None, "resolution_only": ["RESOLUTION"]}} | overrides)
    path = tmp_path / "design.json"
    path.write_text(json.dumps(design))
    return path


def test_repository_design_loads_and_contains_v1_rule():
    design = v2.load_design()
    assert design["n_plan"] == 1500
    assert len(list(v2.cells(design))) == 54
    assert {"margin": 0., "harm_cap": .05, "penalty": 0., "action_set": "all",
            "action_kinds": None} in list(v2.cells(design))


@pytest.mark.parametrize("change", [
    {"n_plan": 1080}, {"minimum_pass_probability": .5}, {"minimum_guard_pass_probability": .1},
    {"bootstrap_draws": 10}, {"calibration_outcomes_permitted": True}, {"confirmation_permitted": True}])
def test_relaxed_design_rejected(tmp_path, change):
    with pytest.raises(ValueError):
        v2.load_design(_design(tmp_path, **change))


@pytest.mark.parametrize("key,value", [("minimum_gain", .001), ("active_harm_limit", .2), ("delta_active", .1)])
def test_relaxed_certificate_rejected(tmp_path, key, value):
    path = _design(tmp_path)
    design = json.loads(path.read_text())
    design["certificate"][key] = value
    path.write_text(json.dumps(design))
    with pytest.raises(ValueError, match="relaxed"):
        v2.load_design(path)


def test_penalty_zero_all_kinds_reproduces_v1_rule():
    rows = _two_actions(groups=4)
    rng = np.random.default_rng(1)
    for _ in range(20):
        scores, harms = rng.normal(0, .2, len(rows)), rng.random(len(rows)) * .2
        expected = select_joint_actions(rows, scores, harms, .05, .1)
        actual = select_penalised_actions(rows, scores, harms, .05, .1, 0.)
        pd.testing.assert_frame_equal(expected, actual)


def test_penalty_and_action_set_change_choice():
    rows = _two_actions()
    kinds = list(rows.action_kind)
    scores = np.array([{"STOP": 0., "RESOLUTION": .1, "CROP": .3}[k] for k in kinds])
    harms = np.array([{"STOP": 0., "RESOLUTION": 0., "CROP": .15}[k] for k in kinds])
    assert select_penalised_actions(rows, scores, harms, 0., .2, 0.).iloc[0].action_kind == "CROP"
    assert select_penalised_actions(rows, scores, harms, 0., .2, 2.).iloc[0].action_kind == "RESOLUTION"
    assert select_penalised_actions(rows, scores, harms, 0., .2, 0., ("RESOLUTION",)).iloc[0].action_kind == "RESOLUTION"
    assert select_penalised_actions(rows, scores, harms, .2, .2, 0., ("RESOLUTION",)).iloc[0].action_kind == "STOP"
    for kinds in [(), ("STOP",)]:
        with pytest.raises(ValueError):
            PenalisedJointPolicy(None, 0., .1, 0., kinds)
    with pytest.raises(ValueError):
        PenalisedJointPolicy(None, 0., .1, -1.)


def _sources(h, a, g):
    return pd.DataFrame({"h": h, "a": a, "g": g}, index=[f"s{i}" for i in range(len(h))])


def test_certificate_is_the_ratio_estimand_and_counts_sources():
    design = v2.load_design()
    rng = np.random.default_rng(2)
    for _ in range(50):
        sources = _sources(rng.random(30) * .2, rng.random(30), np.full(30, .05))
        result = v2.certify(sources, design)
        assert (result["excess_active_harm"] < 0) == (sources.h.mean() / sources.a.mean() < .1)
    clean = _sources(np.zeros(1500), np.full(1500, .6), np.full(1500, .05))
    assert v2.certify(clean, design)["passed"]
    harmful = clean.assign(h=.07)
    assert not v2.certify(harmful, design)["passed"]
    assert not v2.certify(clean.assign(g=.005), design)["passed"]


def test_bootstrap_identity_draw_agrees_with_certificate():
    design = v2.load_design()
    rng = np.random.default_rng(3)
    for h in (0., .02, .05, .09):
        sources = _sources(rng.binomial(1, h, 1500) * 1., np.full(1500, .6), np.full(1500, .05))
        identity = np.arange(1500)[None, :]
        assert v2.pass_probability(sources, 1500, identity, design) == float(v2.certify(sources, design)["passed"])


def test_screen_is_development_only(tmp_path):
    design = v2.load_design(_design(tmp_path))
    with pytest.raises(ValueError, match="development only"):
        v2.oof_predictions(_ledger("calibration"), v2.RankerConfig(3, 1., max_iter=3), 3)
    bad = dict(design, action_sets={"x": ["SET_RESOLUTION"]})
    with pytest.raises(ValueError, match="absent"):
        v2.screen(_ledger(), v2.RankerConfig(3, 1., max_iter=3), bad)


def test_guard_detects_selection_over_noise(tmp_path):
    # 30 cells whose true active harm is 15%: any in-sample pass is luck.
    design = v2.load_design(_design(tmp_path, guard_folds=5))
    rng = np.random.default_rng(4)
    count = 40
    outcomes = [_sources(rng.binomial(1, .15, count) * 1., np.ones(count), np.full(count, .05)) for _ in range(30)]
    draws = rng.integers(0, count, (design["bootstrap_draws"], design["n_plan"]))
    candidates = [{"margin": 0., "harm_cap": .1, "penalty": float(i), "action_set": "all",
                   "action_kinds": None, "gain": .05, "action_rate": 1.,
                   "active_source_weighted_harm": float(o.h.mean()),
                   "pass_probability": v2.pass_probability(o, design["n_plan"], draws, design)}
                  for i, o in enumerate(outcomes)]
    assert v2.choose(candidates, .8) is not None
    guard = v2.selection_guard(candidates, outcomes, design)
    assert not guard["passed"]
    assert guard["mean_held_out_pass_probability"] < .6


def _freeze(tmp_path, monkeypatch, **design):
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    ledger = tmp_path / "ledger.csv"
    ledger.write_text("fixture")
    monkeypatch.setattr(v2, "development_ledger", lambda path: ({}, _ledger(), ledger))
    output = tmp_path / "frozen"
    return output, v2.freeze(plan, output, _design(tmp_path, **design))


def test_freeze_exports_bound_policy_and_rejects_tampering(tmp_path, monkeypatch):
    output, result = _freeze(tmp_path, monkeypatch)
    assert result == "DEVELOPMENT_POLICY_FROZEN"
    model, contract, audit = v2.load_frozen(output)
    assert contract["n_plan"] == 1500 and audit["calibration_outcomes_used"] == 0
    selection = json.loads((output / "selection.json").read_text())
    assert selection["guard"]["passed"] and selection["chosen"]["pass_probability"] >= .8
    assert model.select(_ledger(groups=1)).iloc[0].action_kind == "RESOLUTION"
    selection["chosen"]["penalty"] = 2.
    atomic_write_json(output / "selection.json", selection)
    with pytest.raises(ValueError, match="hash mismatch"):
        v2.load_frozen(output)
    with pytest.raises(FileExistsError):
        v2.freeze(tmp_path / "plan.json", output, _design(tmp_path))


def test_guard_failure_exports_no_model(tmp_path, monkeypatch):
    monkeypatch.setattr(v2, "selection_guard", lambda *args: {"passed": False})
    output, result = _freeze(tmp_path, monkeypatch)
    assert result == "DEVELOPMENT_NO_GO"
    assert not (output / "model.joblib").exists()
    assert json.loads((output / "selection.json").read_text())["best_without_guard"] is not None
    with pytest.raises(ValueError, match="did not pass"):
        v2.load_frozen(output)


def test_cli_requires_explicit_authorization():
    with pytest.raises(SystemExit):
        v2.main(["fit-freeze", "--plan", "missing", "--output", "missing"])
