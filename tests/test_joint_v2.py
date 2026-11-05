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


def test_frozen_policy_applies_the_selected_penalty_and_action_set():
    rows = _two_actions(groups=4)
    policy = PenalisedJointPolicy(v2.RankerConfig(3, 1., max_iter=3), .01, 1., 2., ["RESOLUTION"]).fit(_ledger(groups=30))
    harms = policy.harm_bound.predict_mean(v2.engineer_transfer_features(rows))
    expected = select_penalised_actions(rows, policy.predict(rows), harms, .01, 1., 2., ("RESOLUTION",))
    pd.testing.assert_frame_equal(policy.select(rows), expected)
    assert "CROP" not in set(policy.select(rows).action_kind)


def test_chunked_bootstrap_matches_each_draw_certified_alone():
    design = v2.load_design()
    rng = np.random.default_rng(5)
    sources = _sources(rng.binomial(1, .04, 200) * 1., rng.binomial(1, .6, 200) * 1., rng.normal(.05, .01, 200))
    n, draws = 3000, rng.integers(0, 200, (1400, 3000))
    assert len(np.array_split(draws, len(draws) * n // 2_000_000)) > 1
    expected = np.mean([v2.certify(sources.iloc[draw], design)["passed"] for draw in draws])
    assert v2.pass_probability(sources, n, draws, design) == pytest.approx(expected)


def test_choose_requires_action_then_breaks_ties_by_harm_then_margin():
    cell = {"gain": .05, "action_rate": .5, "active_source_weighted_harm": .04, "pass_probability": .9, "margin": 0.}
    assert v2.choose([dict(cell, action_rate=0., active_source_weighted_harm=None)], .8) is None
    assert v2.choose([dict(cell, pass_probability=.79)], .8) is None
    assert v2.choose([dict(cell, active_source_weighted_harm=.03), cell], .8)["active_source_weighted_harm"] == .03
    assert v2.choose([cell, dict(cell, margin=.1)], .8)["margin"] == .1
    assert v2.choose([cell, dict(cell, gain=.06, active_source_weighted_harm=.09)], .8)["gain"] == .06


def test_source_outcomes_requires_paired_baseline_and_averages_within_source():
    selected = pd.DataFrame({"sample_id": ["a", "a", "b"], "action_kind": ["STOP", "CROP", "STOP"],
        v2.TARGET_COLUMN: [1., 0., 1.], "harmful_probability": [0., 1., 0.]})
    sources = v2.source_outcomes(selected, pd.Series({"a": .25, "b": 1.}))
    assert sources.loc["a"].to_dict() == {"h": .5, "a": .5, "g": .25}
    assert sources.loc["b"].to_dict() == {"h": 0., "a": 0., "g": 0.}
    with pytest.raises(ValueError, match="paired STOP"):
        v2.source_outcomes(selected, pd.Series({"a": .25}))


def test_oof_predictions_never_score_a_source_with_its_own_rows(monkeypatch):
    seen = []
    real = v2.fit_utility
    def spy(training, config, seed):
        seen.append(set(training.sample_id))
        return real(training, config, seed)
    monkeypatch.setattr(v2, "fit_utility", spy)
    rows = _ledger(groups=9)
    v2.oof_predictions(rows, v2.RankerConfig(3, 1., max_iter=3), 3)
    assert len(seen) == 3
    held_out = [set(rows.sample_id) - training for training in seen]
    assert all(held_out) and set().union(*held_out) == set(rows.sample_id)
    assert sum(map(len, held_out)) == rows.sample_id.nunique()


def _rewrite_bound(output, name, document):
    atomic_write_json(output / f"{name}.json", document)
    audit = json.loads((output / "audit.json").read_text())
    audit[f"{name}_sha256"] = v2.sha256_file(output / f"{name}.json")
    atomic_write_json(output / "audit.json", audit)


@pytest.mark.parametrize("field,value,message", [
    ("certificate", {"minimum_gain": .001}, "implementation mismatch"),
    ("scikit_learn_version", "0.0", "implementation mismatch"),
    ("implementation_hashes", {}, "implementation mismatch"),
    ("ranker", {"max_leaf_nodes": 4}, "decision rule mismatch"),
    ("training_groups", ["other"], "decision rule mismatch")])
def test_load_frozen_rejects_contract_drift(tmp_path, monkeypatch, field, value, message):
    output, _ = _freeze(tmp_path, monkeypatch)
    contract = json.loads((output / "contract.json").read_text())
    _rewrite_bound(output, "contract", contract | {field: value})
    with pytest.raises(ValueError, match=message):
        v2.load_frozen(output)


def test_load_frozen_rejects_a_selection_that_disagrees_with_the_model(tmp_path, monkeypatch):
    output, _ = _freeze(tmp_path, monkeypatch)
    selection = json.loads((output / "selection.json").read_text())
    selection["chosen"]["penalty"] += 1.
    _rewrite_bound(output, "selection", selection)
    with pytest.raises(ValueError, match="decision rule mismatch"):
        v2.load_frozen(output)


def test_selection_never_authorizes_progression(tmp_path, monkeypatch):
    output, _ = _freeze(tmp_path, monkeypatch)
    selection = json.loads((output / "selection.json").read_text())
    audit = json.loads((output / "audit.json").read_text())
    assert (selection["ppo_authorized"], selection["deployment_authorized"]) == (False, False)
    assert (selection["calibration_outcomes_used"], selection["confirmation_rows_used"]) == (0, 0)
    assert audit["deployment_authorized"] is False
    assert json.loads((output / "contract.json").read_text())["confirmation_authorized"] is False


def test_contract_records_usage_and_withholds_authorization(tmp_path, monkeypatch):
    output, _ = _freeze(tmp_path, monkeypatch)
    contract = json.loads((output / "contract.json").read_text())
    assert (contract["calibration_outcomes_used"], contract["confirmation_rows_used"]) == (0, 0)
    assert (contract["ppo_authorized"], contract["deployment_authorized"]) == (False, False)


def test_certify_records_kl_bound_without_gating():
    design = v2.load_design()
    clean = _sources(np.zeros(1500), np.full(1500, .6), np.full(1500, .05))
    result = v2.certify(clean, design)
    assert result["excess_active_harm"] < result["excess_active_harm_kl_upper_bound"] < 1
    # EB passes this population and KL is looser; the verdict still follows EB alone.
    assert result["excess_active_harm_kl_upper_bound"] > result["excess_active_harm_upper_bound"]
    assert result["passed"]


@pytest.mark.parametrize("name", ["plan.json", "ledger.csv", "design.json"])
def test_load_frozen_rechecks_bound_inputs(tmp_path, monkeypatch, name):
    output, _ = _freeze(tmp_path, monkeypatch)
    assert v2.load_frozen(output)
    path = tmp_path / name
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="input hash mismatch"):
        v2.load_frozen(output)


def test_load_frozen_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    output, _ = _freeze(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert v2.load_frozen(output)[2]["status"] == "DEVELOPMENT_POLICY_FROZEN"


def test_n80_is_the_smallest_passing_size_in_any_config_order(tmp_path):
    design = v2.load_design(_design(tmp_path, projection_sizes=[3000, 1500]))
    rows = _ledger()
    scores = (rows.action_kind != "STOP").to_numpy(dtype=float)
    candidates, _ = v2.evaluate_cells(rows, scores, np.zeros(len(rows)), design)
    passing = [c for c in candidates if c["projected_pass_probability"]["1500"] >= .8]
    assert passing and all(c["n80"] == 1500 for c in passing)


def test_guard_reports_spread_and_final_cell_agreement(tmp_path, monkeypatch):
    output, _ = _freeze(tmp_path, monkeypatch)
    guard = json.loads((output / "selection.json").read_text())["guard"]
    held_out = [f["held_out_pass_probability"] for f in guard["folds"]]
    assert guard["minimum_held_out_pass_probability"] == min(held_out)
    assert guard["folds_at_minimum_pass_probability"] == sum(p >= .8 for p in held_out)
    assert 0 <= guard["folds_choosing_final_cell"] <= len(held_out)


@pytest.mark.skipif(not Path("outputs/visa_joint_v2_1/audit.json").exists(), reason="local re-freeze absent")
def test_local_frozen_bundle_still_matches_this_source():
    # Editing a hash-bound module silently strands the frozen policy; fail here instead.
    model, contract, audit = v2.load_frozen(Path("outputs/visa_joint_v2_1"))
    assert audit["status"] == "DEVELOPMENT_POLICY_FROZEN"
    assert contract["n_plan"] == 1500 and isinstance(model, PenalisedJointPolicy)
