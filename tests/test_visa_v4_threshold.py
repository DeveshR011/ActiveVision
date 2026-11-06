"""v4 fits one threshold per category and severity; its sealed confirmation runs once."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.experiments import visa_v4_threshold as v4


ACTIONS = ("stop", "resolution:128", "crop:0")


def _table(sources=8, seed=0, categories=("c", "d"), severities=(0, 2), split="development", offset=0):
    rng = np.random.default_rng(seed)
    rows = []
    for category in categories:
        for source in range(sources):
            for severity in severities:
                confidence = float(rng.uniform(.5, 1.))
                for key in ACTIONS:
                    stop = key == "stop"
                    reduction = 0. if stop else float(rng.uniform(-.2, .4))
                    cost = 0. if stop else (1. if key == "resolution:128" else .25)
                    rows.append({"category": category, "split_seed": 0, "severity": severity,
                        "sample_index": source + offset, "hardware_profile": "resident",
                        "sample_id": f"{category}{source + offset}",
                        "action_key": key, "action_kind": "STOP" if stop else "SET_RESOLUTION",
                        "before_confidence": confidence, "after_confidence": confidence if stop else float(rng.uniform(.5, 1.)),
                        "expected_risk_reduction": reduction, "incremental_cost": cost,
                        "expected_utility": reduction - .05 * cost, "affordable": True, "compute_budget": 650.,
                        "remaining_budget_fraction": 1., "harmful_probability": float(rng.uniform(0, .2)),
                        "after_correct": int(rng.integers(0, 2)), "protocol_split": split})
    return pd.DataFrame(rows)


BASELINES = {"fixed_action_keys": ["crop:0", "resolution:128"], "best_fixed_action_key": "resolution:128",
             "cascade_action_keys": ["stop", "resolution:128"], "cascade_confidence": .95}


def _brute(table, category, severity):
    stops = table[(table.action_key == "stop") & (table.category == category) & (table.severity == severity)]
    checks = table[(table.action_key == "resolution:128") & (table.category == category) & (table.severity == severity)]
    values = {t: np.where(stops.before_confidence.to_numpy() < t, checks.expected_utility.to_numpy(),
                          stops.expected_utility.to_numpy()).mean() for t in v4.THRESHOLDS}
    best = max(values.values())
    return min(t for t, value in values.items() if value == best)


def test_each_group_gets_its_best_threshold_and_ties_take_the_lower_one():
    table = _table(seed=4)
    thresholds = v4.fit_thresholds(table)
    assert set(thresholds) == {"c/0", "c/2", "d/0", "d/2"}
    for group, threshold in thresholds.items():
        category, severity = group.split("/")
        assert threshold == _brute(table, category, int(severity))
    # Re-checking never pays here, so every threshold that never re-checks ties: the lowest wins.
    table.loc[table.action_key == "resolution:128", "expected_utility"] = -1.
    assert set(v4.fit_thresholds(table).values()) == {.5}


def test_policy_rechecks_only_below_the_group_threshold():
    table = _table()
    policy = v4.ThresholdPolicy({"c/0": .7, "c/2": 1., "d/0": .5, "d/2": .9})
    selected = policy.select(table)
    stops = table[table.action_key == "stop"].reset_index(drop=True)
    limit = stops.category + "/" + stops.severity.astype(str)
    expected = np.where(stops.before_confidence < limit.map(policy.thresholds), "resolution:128", "stop")
    merged = stops[["category", "severity", "sample_index"]].assign(expected=expected).merge(
        selected[["category", "severity", "sample_index", "action_key"]])
    assert len(selected) == len(stops) and (merged.expected == merged.action_key).all()


def test_one_global_threshold_reproduces_the_tuned_cascade():
    table = _table(seed=7)
    policy = v4.ThresholdPolicy({group: .95 for group in ("c/0", "c/2", "d/0", "d/2")})
    outcomes, metrics = v4.v3.paired_comparison(table, policy.select(table), BASELINES, .05)
    np.testing.assert_allclose(outcomes.voi, outcomes.cascade)
    assert metrics["gain_over_cascade"] == pytest.approx(0.)


@pytest.mark.parametrize("thresholds", [{}, {"c/0": .75}])
def test_thresholds_must_come_from_the_grid(thresholds):
    with pytest.raises(ValueError, match="pre-registered grid"):
        v4.ThresholdPolicy(thresholds)


def test_policy_refuses_unfitted_groups_missing_or_unaffordable_rechecks():
    table = _table()
    with pytest.raises(ValueError, match="outside the fitted"):
        v4.ThresholdPolicy({"c/0": .9}).select(table)
    policy = v4.ThresholdPolicy({g: .9 for g in ("c/0", "c/2", "d/0", "d/2")})
    with pytest.raises(ValueError, match="every state needs"):
        policy.select(table[~((table.action_key == "resolution:128") & (table.sample_index == 0))])
    unaffordable = table.copy()
    unaffordable.loc[unaffordable.action_key == "resolution:128", "affordable"] = False
    with pytest.raises(ValueError, match="always affordable"):
        policy.select(unaffordable)
    with pytest.raises(ValueError, match="duplicate"):
        policy.select(pd.concat([table, table.iloc[[0]]]))


@pytest.fixture
def planned(tmp_path, monkeypatch):
    plan_path = tmp_path / "plan.json"
    paths = {name: tmp_path / name for name in ("development_ledger.csv", "calibration_ledger.csv", "manifest.csv",
                                                 "exposure.json", "labels.csv", "config.yaml", "protocol.yaml")}
    for path in paths.values():
        path.write_text(path.name)
    plan = {"categories": {"c": {}, "d": {}}, "protocol": str(paths["protocol.yaml"]), "config": str(paths["config.yaml"]),
            "confirmation": str(paths["manifest.csv"]), "reserved_confirmation_hashes": ["h"]}
    atomic_write_json(plan_path, plan)
    tables = {"development": _table(seed=1), "calibration": _table(seed=2, split="calibration", offset=8)}
    ledgers = {split: (plan, tables[split], paths[f"{split}_ledger.csv"]) for split in v4.FIT_SPLITS}
    baselines = {"schema": v4.v3.BASELINE_SCHEMA, **BASELINES, "severities": [0, 2], "cost_weight": .05,
                 "plan_sha256": sha256_file(plan_path), "development_ledger_sha256": sha256_file(paths["development_ledger.csv"]),
                 "uses_confirmation_outcomes_for_selection": False, "baseline_rationale": "development-tuned"}
    baselines_path = tmp_path / "baselines.json"
    atomic_write_json(baselines_path, baselines)
    population = pd.DataFrame({"confirmation_id": ["x", "y"], "category": ["c", "d"], "source_sha256": ["h", "h2"]})
    plan["reserved_confirmation_hashes"] = ["h", "h2"]
    monkeypatch.setattr(v4, "_plan", lambda path: (plan, ledgers))
    monkeypatch.setattr(v4, "load_voi_protocol", lambda path: SimpleNamespace(cost_weight=.05))
    monkeypatch.setattr(v4, "MIN_SOURCES", 2)
    monkeypatch.setattr(v4, "validate_confirmation_manifest", lambda path, min_sources: (population, None))
    monkeypatch.setattr(v4, "validate_exposure_record", lambda path, manifest: {})
    monkeypatch.setattr(v4.visa_ensemble, "member_hashes", lambda d, p: {"c": {"0": "m"}, "d": {"0": "n"}})
    monkeypatch.setattr(v4.visa_ensemble, "verify_ensemble", lambda path: plan)
    monkeypatch.setattr(v4.v3, "_rule_hashes", lambda d, p, m: {"c": "r", "d": "s"})
    return SimpleNamespace(plan_path=plan_path, plan=plan, tables=tables, paths=paths, baselines=baselines,
                           baselines_path=baselines_path, rule_dir=tmp_path / "rule", seal=tmp_path / "seal.json",
                           population=population)


def test_fit_reads_development_and_former_fresh_rows_and_records_their_hashes(planned):
    rule = v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)
    pooled = pd.concat(planned.tables.values(), ignore_index=True)
    assert rule["thresholds"] == v4.fit_thresholds(pooled)
    assert rule["fitting_sources"] == pooled.sample_id.nunique()
    assert rule["fitting_ledgers"]["calibration"] == sha256_file(planned.paths["calibration_ledger.csv"])
    assert rule["confirmation_rows_used"] == 0 and rule["risk_certificate"] is None
    assert v4.load_rule(planned.rule_dir)[1].thresholds == rule["thresholds"]
    with pytest.raises(FileExistsError):
        v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)


def test_a_rule_with_another_grid_or_schema_is_refused(planned):
    v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)
    path = planned.rule_dir / "rule.json"
    rule = json.loads(path.read_text())
    atomic_write_json(path, {**rule, "grid": [.5, .9]})
    with pytest.raises(ValueError, match="not a v4"):
        v4.load_rule(planned.rule_dir)


def _seal(world):
    return v4.seal(world.rule_dir, world.baselines_path, world.paths["exposure.json"], world.paths["labels.csv"], world.seal)


def test_seal_binds_the_rule_baselines_and_runners_before_any_outcome(planned):
    v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)
    payload = _seal(planned)
    assert payload["files"]["rule"]["sha256"] == sha256_file(planned.rule_dir / "rule.json")
    assert set(payload["implementation_sha256"]) == {"v4", "v3_confirmation"}
    assert payload["baselines"]["cascade_confidence"] == .95 and payload["confirmation_evaluated"] is False
    assert _seal(planned) == payload
    planned.paths["labels.csv"].write_text("changed")
    with pytest.raises(ValueError, match="sealed file changed: labels"):
        v4.load_seal(planned.seal)


def test_seal_refuses_changed_fitting_ledgers(planned):
    v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)
    planned.paths["calibration_ledger.csv"].write_text("changed")
    with pytest.raises(ValueError, match="fitting ledgers changed"):
        _seal(planned)


def test_seal_refuses_a_rule_missing_a_group(planned):
    v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)
    path = planned.rule_dir / "rule.json"
    rule = json.loads(path.read_text())
    atomic_write_json(path, {**rule, "thresholds": {"c/0": .9}})
    with pytest.raises(ValueError, match="every category and severity"):
        _seal(planned)


@pytest.mark.parametrize("change,value", [("uses_confirmation_outcomes_for_selection", True),
                                          ("development_ledger_sha256", "other"), ("schema", "untuned")])
def test_seal_refuses_other_baselines(planned, change, value):
    v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)
    atomic_write_json(planned.baselines_path, {**planned.baselines, change: value})
    with pytest.raises(ValueError, match="v3 development-tuned"):
        _seal(planned)


def test_seal_needs_exactly_the_reserved_population(planned):
    v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)
    planned.plan["reserved_confirmation_hashes"] = ["h"]
    with pytest.raises(ValueError, match="reservation"):
        _seal(planned)


def test_a_changed_runner_or_ensemble_after_sealing_is_refused(planned, monkeypatch):
    v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)
    _seal(planned)
    monkeypatch.setattr(v4.visa_ensemble, "member_hashes", lambda d, p: {"c": {"0": "other"}, "d": {"0": "n"}})
    with pytest.raises(ValueError, match="ensemble changed"):
        v4.load_seal(planned.seal)
    data = json.loads(planned.seal.read_text())
    atomic_write_json(planned.seal, {**data, "implementation_sha256": {"v4": "old"}})
    with pytest.raises(ValueError, match="runner changed"):
        v4.load_seal(planned.seal)


@pytest.fixture
def sealed(planned, monkeypatch, tmp_path):
    v4.fit(planned.plan_path, planned.baselines_path, planned.rule_dir)
    _seal(planned)
    confirmation = _table(seed=9, split="confirmation")
    protocol = SimpleNamespace(gate_hardware_profile="resident", go_no_go=SimpleNamespace(
        min_gain_over_stop=-1., min_gain_over_cascade=-1., max_harmful_action_rate=1., require_all_category_folds=True))
    calls = []

    def generate(data, plan_path, plan, population, output, seal_hash):
        assert list(planned.registry.glob("attempt-*.json"))  # Reserved before outcomes exist.
        calls.append(seal_hash)
        return confirmation, protocol

    planned.registry = tmp_path / "registry"
    monkeypatch.setattr(v4.v3, "_generate", generate)
    monkeypatch.setattr(v4, "run_heartbeat", lambda directory: nullcontext())
    planned.__dict__.update(calls=calls, confirmation=confirmation, output=tmp_path / "confirmation")
    return planned


def test_confirmation_reserves_then_evaluates_once(sealed):
    result = v4.confirm(sealed.seal, sealed.output, registry=sealed.registry)
    stages = [json.loads(p.read_text())["stage"] for p in sorted(sealed.registry.glob("attempt-*.json"))]
    assert stages == ["generation", "evaluation"] and result["attempt"]["context"] == "first_sealed_evaluation"
    assert result["status"] == "VISA_V4_CONFIRMATION_PASS" and result["risk_certificate"] is None
    assert result["ppo_authorized"] is False and result["deployment_authorized"] is False
    stops = sealed.confirmation[sealed.confirmation.action_key == "stop"]
    assert result["accuracy"]["stop"] == pytest.approx(stops.after_correct.mean())
    with pytest.raises(FileExistsError, match="no second confirmation"):
        v4.confirm(sealed.seal, sealed.output, registry=sealed.registry)
    assert len(sealed.calls) == 1


def test_a_second_evaluation_elsewhere_is_corrective(sealed, tmp_path):
    v4.confirm(sealed.seal, sealed.output, registry=sealed.registry)
    again = v4.confirm(sealed.seal, tmp_path / "again", registry=sealed.registry)
    assert again["attempt"]["context"] == "corrective"


def test_cli_requires_authorization_and_routes_stages(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        v4.main(["confirm"])
    assert "--authorize-confirmation" in capsys.readouterr().err
    monkeypatch.setattr(v4, "fit", lambda *args: {"stage": "fit"})
    monkeypatch.setattr(v4, "seal", lambda *args: {"stage": "seal"})
    monkeypatch.setattr(v4, "confirm", lambda *args: {"stage": "confirm"})
    for stage, extra in (("fit", []), ("seal", []), ("confirm", ["--authorize-confirmation"])):
        assert v4.main([stage, *extra]) == 0
        assert json.loads(capsys.readouterr().out) == {"stage": stage}
