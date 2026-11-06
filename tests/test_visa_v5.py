"""v5 picks its harm penalty out of fold, seals before outcomes and confirms once."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.experiments import visa_v5 as v5


ACTIONS = ("stop", "resolution:128", "crop:0")


def _table(sources=20, seed=0, categories=("c", "d"), severities=(0, 2), split="development", offset=0):
    rng = np.random.default_rng(seed)
    rows = []
    for category in categories:
        for source in range(sources):
            label = int(source % 3 == 0)
            for severity in severities:
                confidence = float(rng.uniform(.5, 1.))
                for key in ACTIONS:
                    stop = key == "stop"
                    reduction = 0. if stop else float(rng.uniform(-.2, .4))
                    cost = 0. if stop else (1. if key == "resolution:128" else .25)
                    rows.append({"category": category, "split_seed": 0, "severity": severity,
                        "sample_index": source + offset, "hardware_profile": "resident",
                        "sample_id": f"{category}{source + offset}", "label": label, "action_key": key,
                        "action_kind": "STOP" if stop else "SET_RESOLUTION", "before_confidence": confidence,
                        "after_confidence": confidence if stop else float(rng.uniform(.5, 1.)),
                        "expected_risk_reduction": reduction, "incremental_cost": cost,
                        "expected_utility": reduction - .05 * cost, "affordable": True, "compute_budget": 650.,
                        "remaining_budget_fraction": 1., "harmful_probability": 0. if stop else float(rng.uniform(0, .4)),
                        "after_correct": int(rng.integers(0, 2)), "protocol_split": split})
    return pd.DataFrame(rows)


BASELINES = {"fixed_action_keys": ["crop:0", "resolution:128"], "best_fixed_action_key": "resolution:128",
             "cascade_action_keys": ["stop", "resolution:128"], "cascade_confidence": .95, "severities": [0, 2]}


def test_zero_penalty_matches_the_v4_fit_and_a_large_penalty_rechecks_less():
    table = _table(seed=3)
    assert v5.fit_thresholds(table, 0.) == v5.v4.fit_thresholds(table)
    free = v5.v4.ThresholdPolicy(v5.fit_thresholds(table, 0.)).select(table)
    careful = v5.v4.ThresholdPolicy(v5.fit_thresholds(table, 3.)).select(table)
    assert (careful.action_key != "stop").sum() <= (free.action_key != "stop").sum()
    assert careful.harmful_probability.mean() <= free.harmful_probability.mean()


def test_reweighting_moves_the_anomaly_share():
    by_source = pd.DataFrame({"label": [1, 0, 0, 0], "harm": [.4, 0., 0., 0.]})
    assert v5.reweighted(by_source, "harm", .25) == pytest.approx(.1)
    assert v5.reweighted(by_source, "harm", .5) == pytest.approx(.2)


def test_out_of_fold_thresholds_never_see_their_validation_sources(monkeypatch):
    table = _table(sources=30, seed=1)
    seen = []
    original = v5.fit_thresholds

    def recording(rows, penalty):
        seen.append(set(rows.sample_id))
        return original(rows, penalty)

    monkeypatch.setattr(v5, "fit_thresholds", recording)
    selections = []
    real_select = v5.v4.ThresholdPolicy.select
    monkeypatch.setattr(v5.v4.ThresholdPolicy, "select",
                        lambda self, rows: selections.append(set(rows.sample_id)) or real_select(self, rows))
    scores = v5.out_of_fold(table, 1., BASELINES, .05)
    assert len(seen) == v5.FOLDS and all(not fit & held for fit, held in zip(seen, selections))
    assert set().union(*selections) == set(table.sample_id)
    assert 0 <= scores["harm_at_half_anomalous"] <= 1 and scores["penalty"] == 1.


def test_the_smallest_penalty_meeting_both_margins_is_chosen(monkeypatch):
    results = {0.: (.08, .03), .5: (.06, .03), 1.: (.04, .02), 2.: (.02, .01), 3.: (.01, .005)}
    monkeypatch.setattr(v5, "out_of_fold", lambda rows, penalty, b, w: {
        "penalty": penalty, "harm_at_half_anomalous": results[penalty][0], "gain_at_holdout_mix": results[penalty][1]})
    selection = v5.choose_penalty(None, BASELINES, .05)
    assert selection["status"] == "DEVELOPMENT_RULE_CHOSEN" and selection["chosen"]["penalty"] == 1.
    results.update({1.: (.04, .01)})
    assert v5.choose_penalty(None, BASELINES, .05)["status"] == "DEVELOPMENT_NO_GO"


@pytest.fixture
def planned(tmp_path, monkeypatch):
    directory = tmp_path / "experiment"
    directory.mkdir()
    plan_path = directory / "plan.json"
    held = directory / "holdout"
    held.mkdir()
    for name in ("manifest.csv", "labels.csv"):
        (held / name).write_text(name)
    for split in v5.visa_v5_plan.OUTCOME_SPLITS:
        (directory / f"{split}_ledger.csv").write_text(split)
    (tmp_path / "config.yaml").write_text("config")
    (tmp_path / "protocol.yaml").write_text("protocol")
    population = pd.DataFrame({"confirmation_id": ["x", "y"], "category": ["c", "d"], "source_sha256": ["h", "i"]})
    atomic_write_json(held / "record.json", {"prior_policy_evaluations": 0,
                                              "sources": [{"source_sha256": "h"}, {"source_sha256": "i"}]})
    plan = {"categories": {"c": {}, "d": {}}, "confirmation": str(held / "manifest.csv"),
            "config": str(tmp_path / "config.yaml"), "protocol": str(tmp_path / "protocol.yaml"),
            "reserved_confirmation_hashes": ["h", "i"],
            "v5": {"labels": str(held / "labels.csv"), "record": str(held / "record.json")}}
    atomic_write_json(plan_path, plan)
    rows = pd.concat([_table(seed=1), _table(seed=2, split="calibration", offset=20)], ignore_index=True)
    monkeypatch.setattr(v5, "fitting_rows", lambda path: (rows, {s: sha256_file(directory / f"{s}_ledger.csv")
                                                                 for s in v5.visa_v5_plan.OUTCOME_SPLITS}))
    monkeypatch.setattr(v5, "load_voi_protocol", lambda path: SimpleNamespace(cost_weight=.05))
    monkeypatch.setattr(v5, "LAMBDAS", (0., 1.))
    monkeypatch.setattr(v5.v3, "CASCADE_THRESHOLDS", (.9, .95))
    monkeypatch.setattr(v5.v3, "MAX_CASCADE_STAGES", 1)
    monkeypatch.setattr(v5, "MAX_HARM_AT_HALF_ANOMALOUS", 1.)
    monkeypatch.setattr(v5, "MIN_HOLDOUT_MIX_GAIN", -1.)
    monkeypatch.setattr(v5.visa_v5_plan, "verify_v5", lambda path: plan)
    monkeypatch.setattr(v5, "MIN_SOURCES", 2)
    monkeypatch.setattr(v5, "validate_confirmation_manifest", lambda path, min_sources: (population, None))
    monkeypatch.setattr(v5.visa_ensemble, "member_hashes", lambda d, p: {"c": {"0": "m"}, "d": {"0": "n"}})
    monkeypatch.setattr(v5.v3, "_rule_hashes", lambda d, p, m: {"c": "r", "d": "s"})
    return SimpleNamespace(plan_path=plan_path, plan=plan, rows=rows, rule_dir=tmp_path / "rule",
                           seal=tmp_path / "seal.json", held=held, tmp=tmp_path)


def test_fit_tunes_the_cascade_on_the_fitting_rows_and_writes_a_bound_rule(planned):
    result = v5.fit(planned.plan_path, planned.rule_dir)
    rule = result["rule"]
    assert rule["penalty"] == 0. and rule["holdout_rows_used"] == 0 and rule["risk_certificate"] is None
    assert rule["thresholds"] == v5.fit_thresholds(planned.rows, 0.)
    baselines = json.loads((planned.rule_dir / "baselines.json").read_text())
    assert baselines["tuning"]["sources"] == planned.rows.sample_id.nunique()
    assert baselines["uses_holdout_outcomes_for_selection"] is False
    assert v5.load_rule(planned.rule_dir)[1].thresholds == rule["thresholds"]
    with pytest.raises(FileExistsError):
        v5.fit(planned.plan_path, planned.rule_dir)


def test_no_eligible_penalty_exports_no_rule(planned, monkeypatch):
    monkeypatch.setattr(v5, "MIN_HOLDOUT_MIX_GAIN", 10.)
    assert v5.fit(planned.plan_path, planned.rule_dir)["status"] == "DEVELOPMENT_NO_GO"
    assert not (planned.rule_dir / "rule.json").exists()


def test_a_baseline_changed_after_fitting_is_refused(planned):
    v5.fit(planned.plan_path, planned.rule_dir)
    atomic_write_json(planned.rule_dir / "baselines.json", {"changed": True})
    with pytest.raises(ValueError, match="baselines changed"):
        v5.load_rule(planned.rule_dir)


def test_seal_binds_the_holdout_and_every_runner(planned):
    v5.fit(planned.plan_path, planned.rule_dir)
    payload = v5.seal(planned.rule_dir, planned.seal)
    assert set(payload["implementation_sha256"]) == {"v5", "v5_plan", "v4", "v3_confirmation", "ensemble"}
    assert payload["files"]["labels"]["sha256"] == sha256_file(planned.held / "labels.csv")
    assert payload["confirmation_evaluated"] is False and payload["source_hashes"] == ["h", "i"]
    assert v5.seal(planned.rule_dir, planned.seal) == payload
    (planned.held / "labels.csv").write_text("changed")
    with pytest.raises(ValueError, match="sealed file changed: labels"):
        v5.load_seal(planned.seal)


def test_seal_refuses_a_holdout_record_that_was_evaluated(planned):
    v5.fit(planned.plan_path, planned.rule_dir)
    atomic_write_json(planned.held / "record.json", {"prior_policy_evaluations": 1,
                                                     "sources": [{"source_sha256": "h"}, {"source_sha256": "i"}]})
    with pytest.raises(ValueError, match="never-scored"):
        v5.seal(planned.rule_dir, planned.seal)


def test_seal_refuses_changed_fitting_ledgers(planned):
    v5.fit(planned.plan_path, planned.rule_dir)
    (planned.plan_path.parent / "calibration_ledger.csv").write_text("changed")
    with pytest.raises(ValueError, match="fitting ledgers changed"):
        v5.seal(planned.rule_dir, planned.seal)


@pytest.fixture
def sealed(planned, monkeypatch):
    v5.fit(planned.plan_path, planned.rule_dir)
    v5.seal(planned.rule_dir, planned.seal)
    holdout = _table(sources=6, seed=9, split="confirmation", offset=40)
    protocol = SimpleNamespace(gate_hardware_profile="resident", go_no_go=SimpleNamespace(
        min_gain_over_stop=-1., min_gain_over_cascade=-1., max_harmful_action_rate=1., require_all_category_folds=True))
    calls, registry = [], planned.tmp / "registry"

    def generate(data, plan_path, plan, population, output, seal_hash):
        assert list(registry.glob("attempt-*.json"))
        calls.append(seal_hash)
        return holdout, protocol

    monkeypatch.setattr(v5.v3, "_generate", generate)
    monkeypatch.setattr(v5, "run_heartbeat", lambda directory: nullcontext())
    planned.__dict__.update(calls=calls, registry=registry, output=planned.tmp / "confirmation")
    return planned


def test_confirmation_reserves_first_and_runs_once(sealed):
    result = v5.confirm(sealed.seal, sealed.output, registry=sealed.registry)
    stages = [json.loads(p.read_text())["stage"] for p in sorted(sealed.registry.glob("attempt-*.json"))]
    assert stages == ["generation", "evaluation"] and result["attempt"]["context"] == "first_sealed_evaluation"
    assert result["status"] == "VISA_V5_CONFIRMATION_PASS" and result["risk_certificate"] is None
    assert result["ppo_authorized"] is False and result["deployment_authorized"] is False
    with pytest.raises(FileExistsError, match="no second confirmation"):
        v5.confirm(sealed.seal, sealed.output, registry=sealed.registry)
    assert len(sealed.calls) == 1


def test_cli_requires_authorization_and_routes_stages(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        v5.main(["confirm"])
    assert "--authorize-confirmation" in capsys.readouterr().err
    monkeypatch.setattr(v5, "fit", lambda *args: {"stage": "fit"})
    monkeypatch.setattr(v5, "seal", lambda *args: {"stage": "seal"})
    monkeypatch.setattr(v5, "confirm", lambda *args: {"stage": "confirm"})
    for stage, extra in (("fit", []), ("seal", []), ("confirm", ["--authorize-confirmation"])):
        assert v5.main([stage, *extra]) == 0
        assert json.loads(capsys.readouterr().out) == {"stage": stage}
