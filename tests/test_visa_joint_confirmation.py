"""v3 baselines are tuned on development only; the sealed confirmation runs once."""

from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.model import STATE_COLUMNS
from activevision.experiments import visa_joint_confirmation as confirmation


ACTIONS = ("stop", "a", "b", "c")


def _table(sources=6, seed=0, split="development", severities=(0, 2)):
    rng = np.random.default_rng(seed)
    rows = []
    for source in range(sources):
        for severity in severities:
            for key in ACTIONS:
                stop = key == "stop"
                reduction = 0. if stop else float(rng.uniform(-.1, .3))
                cost = 0. if stop else float(rng.choice([.25, 1.]))
                rows.append({"category": "c", "split_seed": 0, "severity": severity, "sample_index": source,
                    "hardware_profile": "resident", "sample_id": f"s{source}", "action_key": key,
                    "action_kind": "STOP" if stop else "CROP", "expected_risk_reduction": reduction,
                    "incremental_cost": cost, "expected_utility": reduction - .05 * cost,
                    "after_confidence": float(rng.uniform(.4, 1.)), "affordable": True, "compute_budget": 650.,
                    "remaining_budget_fraction": 1., "harmful_probability": float(rng.uniform(0, .2)),
                    "protocol_split": split})
    return pd.DataFrame(rows)


def _reference_cascade(table, keys, threshold, cost_weight):
    """Per-state port of the v5 paired-comparison cascade."""
    values = {}
    for state, rows in table.groupby(list(STATE_COLUMNS)):
        indexed = rows.set_index("action_key")
        spent, last = 0., indexed.loc["stop"]
        for key in keys:
            candidate = indexed.loc[key]
            if spent + candidate.incremental_cost > candidate.compute_budget * candidate.remaining_budget_fraction:
                break
            spent += candidate.incremental_cost
            last = candidate
            if candidate.after_confidence >= threshold:
                break
        values[state] = last.expected_risk_reduction - cost_weight * spent
    return pd.Series(values)


@pytest.mark.parametrize("keys,threshold", [(["stop", "a"], .7), (["stop", "b", "a", "c"], .9),
                                            (["stop", "c", "b"], 1.), (["stop", "a"], 0.)])
def test_vectorised_cascade_matches_the_v5_per_state_cascade(keys, threshold):
    table = _table(seed=3)
    value, _ = confirmation.cascade_values(confirmation.wide(table), keys, threshold, .05)
    reference = _reference_cascade(table, keys, threshold, .05)
    np.testing.assert_allclose(value.to_numpy(), reference.loc[value.index].to_numpy())


def test_cascade_ends_at_the_last_stage_that_fits_the_budget():
    table = _table(sources=1, severities=(0,))
    table["after_confidence"] = 0.
    table.loc[table.action_key == "b", "incremental_cost"] = 700.
    value, cost = confirmation.cascade_values(confirmation.wide(table), ["stop", "a", "b", "c"], .9, .05)
    a = table[table.action_key == "a"].iloc[0]
    assert cost.iloc[0] == a.incremental_cost
    assert value.iloc[0] == pytest.approx(a.expected_risk_reduction - .05 * a.incremental_cost)


@pytest.mark.parametrize("keys,threshold", [(["a"], .9), (["stop", "a", "a"], .9), (["stop"], 1.1), ([], .5)])
def test_invalid_cascades_are_refused(keys, threshold):
    with pytest.raises(ValueError, match="invalid cascade"):
        confirmation.cascade_values(confirmation.wide(_table()), keys, threshold, .05)


def test_states_must_carry_every_action_exactly_once():
    table = _table()
    with pytest.raises(ValueError, match="every action"):
        confirmation.wide(table.drop(index=1))
    with pytest.raises(ValueError, match="duplicate"):
        confirmation.wide(pd.concat([table, table.iloc[[0]]]))


def test_unaffordable_fixed_action_falls_back_to_stop():
    table = _table(sources=1, severities=(0,))
    table.loc[table.action_key == "a", "affordable"] = False
    states = confirmation.wide(table)
    assert confirmation.fixed_values(states, "a").iloc[0] == states["expected_utility"]["stop"].iloc[0]


def test_tuning_searches_the_preregistered_grid_and_keeps_the_best_cascade():
    table = _table(sources=8, seed=5)
    settings = confirmation.tune(table, .05)
    tuning = settings["tuning"]
    assert tuning["cascade_grid_size"] == (3 + 6 + 6) * len(confirmation.CASCADE_THRESHOLDS)
    assert settings["fixed_action_keys"] == ["a", "b", "c"] and settings["severities"] == [0, 2]
    states = confirmation.wide(table)
    best = max(confirmation.source_mean(confirmation.cascade_values(states, ["stop", *seq], t, .05)[0], states)
               for seq in (["a"], ["b"], ["c"], ["a", "b"], ["c", "b", "a"]) for t in confirmation.CASCADE_THRESHOLDS)
    assert tuning["top_cascades"][0]["value"] >= best
    chosen = confirmation.cascade_values(states, settings["cascade_action_keys"], settings["cascade_confidence"], .05)[0]
    assert confirmation.source_mean(chosen, states) == tuning["top_cascades"][0]["value"]
    fixed = tuning["fixed_values"]
    assert fixed[settings["best_fixed_action_key"]] == max(fixed.values())


def test_ties_prefer_the_cheaper_then_shorter_cascade():
    table = _table(sources=2, severities=(0,))
    table["expected_risk_reduction"] = 0.
    table["expected_utility"] = -.05 * table.incremental_cost
    table["after_confidence"] = 1.
    settings = confirmation.tune(table, .05)
    # Every cascade halts at STOP, so all tie at zero cost: the shortest, lowest keys win.
    assert settings["cascade_action_keys"] == ["stop", "a"] and settings["cascade_confidence"] == .5


def test_tuning_refuses_rows_outside_development():
    with pytest.raises(ValueError, match="development only"):
        confirmation.tune(_table(split="calibration"), .05)


def _settings():
    return {"fixed_action_keys": ["a", "b"], "best_fixed_action_key": "b",
            "cascade_action_keys": ["stop", "a"], "cascade_confidence": .9}


def _choose(table, key):
    return table[table.action_key == key].reset_index(drop=True)


def test_paired_comparison_scores_every_reference_on_the_same_states():
    table = _table()
    outcomes, metrics = confirmation.paired_comparison(table, _choose(table, "c"), _settings(), .05)
    by_source = outcomes.groupby("sample_id").mean(numeric_only=True)
    utility = table.pivot_table(index="sample_id", columns="action_key", values="expected_utility")
    assert metrics["voi"] == pytest.approx(utility.c.mean())
    assert metrics["gain_over_stop"] == pytest.approx(utility.c.mean() - utility.stop.mean())
    assert metrics["gain_over_best_fixed"] == pytest.approx(utility.c.mean() - utility.b.mean())
    assert metrics["gain_over_cascade"] == pytest.approx(by_source.voi.mean() - by_source.cascade.mean())
    assert metrics["action_rate"] == 1. and metrics["sources"] == 6 and metrics["states"] == 12


def test_paired_comparison_needs_one_choice_for_every_state():
    table = _table()
    chosen = _choose(table, "c")
    with pytest.raises(ValueError, match="exactly one action"):
        confirmation.paired_comparison(table, chosen.iloc[1:], _settings(), .05)
    with pytest.raises(ValueError, match="exactly one action"):
        confirmation.paired_comparison(table, pd.concat([chosen.iloc[1:], chosen.iloc[[1]]]), _settings(), .05)
    moved = chosen.copy()
    moved.loc[0, "sample_index"] = 99
    with pytest.raises(ValueError, match="cover"):
        confirmation.paired_comparison(table, moved, _settings(), .05)


def test_bootstrap_is_seeded_and_reported_but_never_gates():
    table = _table(sources=20)
    outcomes, metrics = confirmation.paired_comparison(table, _choose(table, "c"), _settings(), .05)
    first, second = confirmation.bootstrap(outcomes), confirmation.bootstrap(outcomes)
    assert first == second and first["gate"] is False
    low, high = first["gain_over_cascade"]
    assert low <= metrics["gain_over_cascade"] <= high


def test_records_are_immutable(tmp_path):
    path = tmp_path / "record.json"
    confirmation.immutable_json(path, {"a": 1})
    confirmation.immutable_json(path, {"a": 1})
    with pytest.raises(FileExistsError, match="new versioned"):
        confirmation.immutable_json(path, {"a": 2})


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    seal_path = tmp_path / "seal.json"
    atomic_write_json(seal_path, {"seal": 1})
    table = _table(split="confirmation")
    data = {"source_hashes": ["h"], "min_sources": 6, "scope": "held_out_visa_not_unseen_dataset_transfer",
            "baselines": {**_settings(), "cost_weight": .05},
            "files": {"certified/verdict.json": {"path": str(tmp_path / "certified" / "verdict.json")},
                      "certified/model.joblib": {"sha256": "m"}, "protocol": {"sha256": "p"}}}
    state = SimpleNamespace(events=[], seal_path=seal_path, output=tmp_path / "confirmation",
                            registry=tmp_path / "registry")
    policy = SimpleNamespace(estimator=SimpleNamespace(select=lambda rows: _choose(rows, "c")))
    protocol = SimpleNamespace(gate_hardware_profile="resident", go_no_go=SimpleNamespace(
        min_gain_over_stop=-1., min_gain_over_cascade=-1., max_harmful_action_rate=1., require_all_category_folds=True))

    def generate(data, plan_path, plan, population, output, seal_hash):
        # Exposure is reserved before labels or outcomes are read.
        assert [p.name for p in state.registry.glob("attempt-*.json")]
        state.events.append(("generate", seal_hash))
        return table, protocol

    monkeypatch.setattr(confirmation, "load_seal", lambda path: (data, Path("plan.json"), {}, None))
    monkeypatch.setattr(confirmation, "_certified", lambda bundle: (policy, None, None))
    monkeypatch.setattr(confirmation, "_generate", generate)
    monkeypatch.setattr(confirmation, "run_heartbeat", lambda directory: nullcontext())
    return state


def _attempts(registry):
    return [json.loads(p.read_text()) for p in sorted(registry.glob("attempt-*.json"))]


def test_confirmation_reserves_generation_then_evaluation_and_runs_once(sealed):
    result = confirmation.confirm(sealed.seal_path, sealed.output, registry=sealed.registry)
    assert [a["stage"] for a in _attempts(sealed.registry)] == ["generation", "evaluation"]
    assert result["attempt"]["context"] == "first_sealed_evaluation"
    assert result["status"] == "VISA_V3_CONFIRMATION_PASS" and result["policy_refitted"] is False
    assert result["ppo_authorized"] is False and result["deployment_authorized"] is False
    assert result["outcomes_sha256"] == sha256_file(sealed.output / "outcomes.csv")
    with pytest.raises(FileExistsError, match="no second confirmation"):
        confirmation.confirm(sealed.seal_path, sealed.output, registry=sealed.registry)
    assert len(sealed.events) == 1


def test_a_second_evaluation_elsewhere_is_corrective(sealed, tmp_path):
    confirmation.confirm(sealed.seal_path, sealed.output, registry=sealed.registry)
    result = confirmation.confirm(sealed.seal_path, tmp_path / "again", registry=sealed.registry)
    assert result["attempt"]["context"] == "corrective"
    assert result["verdict"]["inspection_evidence_status"] == "CORRECTIVE"


def test_missing_the_fixed_margin_is_a_no_go(sealed, monkeypatch):
    protocol = SimpleNamespace(gate_hardware_profile="resident", go_no_go=SimpleNamespace(
        min_gain_over_stop=10., min_gain_over_cascade=.005, max_harmful_action_rate=.1, require_all_category_folds=True))
    original = confirmation._generate
    monkeypatch.setattr(confirmation, "_generate", lambda *args: (original(*args)[0], protocol))
    result = confirmation.confirm(sealed.seal_path, sealed.output, registry=sealed.registry)
    assert result["status"] == "VISA_V3_CONFIRMATION_NO_GO"


def test_confirmation_requires_explicit_authorization(capsys):
    with pytest.raises(SystemExit):
        confirmation.main(["confirm"])
    assert "--authorize-confirmation" in capsys.readouterr().err


@pytest.fixture
def sealable(tmp_path, monkeypatch):
    bundle = tmp_path / "certified"
    bundle.mkdir()
    for name in ("model.joblib", "contract.json", "audit.json", "verdict.json", "selected.csv", "release.json"):
        (bundle / name).write_text(name)
    directory = tmp_path / "experiment"
    directory.mkdir()
    plan_path = directory / "plan.json"
    paths = {name: tmp_path / name for name in ("manifest.csv", "exposure.json", "labels.csv", "config.yaml",
                                                 "protocol.yaml", "development_ledger.csv")}
    for path in paths.values():
        path.write_text(path.name)
    plan = {"categories": {"c": {}}, "confirmation": str(paths["manifest.csv"]), "config": str(paths["config.yaml"]),
            "protocol": str(paths["protocol.yaml"]), "reserved_confirmation_hashes": ["h"]}
    atomic_write_json(plan_path, plan)
    baselines = {"schema": confirmation.BASELINE_SCHEMA, **_settings(), "severities": [0], "cost_weight": .05,
                 "plan_sha256": sha256_file(plan_path), "development_ledger_sha256": sha256_file(paths["development_ledger.csv"]),
                 "uses_confirmation_outcomes_for_selection": False, "baseline_rationale": "tuned on development"}
    baselines_path = tmp_path / "baselines.json"
    atomic_write_json(baselines_path, baselines)
    population = pd.DataFrame({"confirmation_id": ["x"], "category": ["c"], "source_sha256": ["h"]})
    monkeypatch.setattr(confirmation, "MIN_SOURCES", 1)
    monkeypatch.setattr(confirmation, "_certified", lambda b: (None, plan_path, plan))
    monkeypatch.setattr(confirmation, "validate_confirmation_manifest", lambda path, min_sources: (population, None))
    monkeypatch.setattr(confirmation, "validate_exposure_record", lambda path, manifest: {})
    monkeypatch.setattr(confirmation, "verified_ledger",
                        lambda path, split: (plan, None, paths["development_ledger.csv"]))
    monkeypatch.setattr(confirmation.visa_ensemble, "member_hashes", lambda d, p: {"c": {"0": "m"}})
    monkeypatch.setattr(confirmation, "_rule_hashes", lambda d, p, m: {"c": "r"})
    return SimpleNamespace(bundle=bundle, baselines=baselines, baselines_path=baselines_path, paths=paths,
                           output=tmp_path / "seal.json")


def _seal(world):
    return confirmation.seal(world.bundle, world.baselines_path, world.paths["exposure.json"],
                             world.paths["labels.csv"], world.output)


def test_seal_binds_every_input_before_any_outcome_exists(sealable):
    payload = _seal(sealable)
    assert payload["confirmation_evaluated"] is False and payload["source_hashes"] == ["h"]
    assert payload["files"]["labels"]["sha256"] == sha256_file(sealable.paths["labels.csv"])
    assert payload["baselines"]["cascade_action_keys"] == ["stop", "a"]
    assert payload["implementation_sha256"] == sha256_file(Path(confirmation.__file__))
    assert _seal(sealable) == payload


@pytest.mark.parametrize("change,value", [("uses_confirmation_outcomes_for_selection", True),
    ("development_ledger_sha256", "other"), ("plan_sha256", "other"), ("schema", "untuned"), ("baseline_rationale", " ")])
def test_seal_refuses_baselines_not_tuned_on_this_development(sealable, change, value):
    atomic_write_json(sealable.baselines_path, {**sealable.baselines, change: value})
    with pytest.raises(ValueError, match="development-tuned"):
        _seal(sealable)
    assert not sealable.output.exists()


def test_a_changed_seal_input_or_runner_is_refused(sealable, monkeypatch):
    _seal(sealable)
    sealable.paths["labels.csv"].write_text("changed")
    with pytest.raises(ValueError, match="sealed file changed: labels"):
        confirmation.load_seal(sealable.output)
    sealable.paths["labels.csv"].write_text("labels.csv")
    data = json.loads(sealable.output.read_text())
    atomic_write_json(sealable.output, {**data, "implementation_sha256": "old"})
    with pytest.raises(ValueError, match="runner changed"):
        confirmation.load_seal(sealable.output)


def test_a_changed_ensemble_or_population_after_sealing_is_refused(sealable, monkeypatch):
    _seal(sealable)
    monkeypatch.setattr(confirmation.visa_ensemble, "verify_ensemble", lambda path: {})
    monkeypatch.setattr(confirmation.visa_ensemble, "member_hashes", lambda d, p: {"c": {"0": "other"}})
    with pytest.raises(ValueError, match="ensemble changed"):
        confirmation.load_seal(sealable.output)
    monkeypatch.setattr(confirmation.visa_ensemble, "member_hashes", lambda d, p: {"c": {"0": "m"}})
    population = pd.DataFrame({"confirmation_id": ["y"], "category": ["c"], "source_sha256": ["other"]})
    monkeypatch.setattr(confirmation, "validate_confirmation_manifest", lambda path, min_sources: (population, None))
    with pytest.raises(ValueError, match="population changed"):
        confirmation.load_seal(sealable.output)


@pytest.mark.parametrize("population,message", [
    (pd.DataFrame({"confirmation_id": ["x", "y"], "category": ["c", "c"], "source_sha256": ["h", "i"]}), "120 reserved"),
    (pd.DataFrame({"confirmation_id": ["x"], "category": ["c"], "source_sha256": ["i"]}), "reservation")])
def test_seal_needs_exactly_the_reserved_population(sealable, monkeypatch, population, message):
    monkeypatch.setattr(confirmation, "validate_confirmation_manifest", lambda path, min_sources: (population, None))
    with pytest.raises(ValueError, match=message):
        _seal(sealable)


def test_rules_must_bind_this_plan_and_its_members(tmp_path):
    atomic_write_json(tmp_path / "plan.json", {"p": 1})
    plan, members = {"categories": {"c": {}}}, {"c": {"0": "m"}}
    rule = tmp_path / "ensemble_c.json"
    atomic_write_json(rule, {"plan_sha256": sha256_file(tmp_path / "plan.json"), "members": members["c"]})
    assert confirmation._rule_hashes(tmp_path, plan, members) == {"c": sha256_file(rule)}
    with pytest.raises(ValueError, match="rule binding"):
        confirmation._rule_hashes(tmp_path, plan, {"c": {"0": "other"}})


@pytest.fixture
def certified(tmp_path, monkeypatch):
    plan_path = tmp_path / "plan.json"
    atomic_write_json(plan_path, {"plan": 1})
    policy = SimpleNamespace(verdict={"status": "CALIBRATION_PASS",
                                      "lifecycle_binding": {"plan_variant": confirmation.visa_ensemble.VARIANT}},
                             contract={"plan_path": str(plan_path), "plan_sha256": sha256_file(plan_path)},
                             estimator=SimpleNamespace(select=lambda rows: _choose(rows, "c")))
    monkeypatch.setattr(confirmation, "CertifiedJointPolicyV2", lambda bundle: policy)
    monkeypatch.setattr(confirmation.visa_ensemble, "verify_ensemble", lambda path: {"protocol": "protocol.yaml"})
    return SimpleNamespace(policy=policy, plan_path=plan_path)


@pytest.mark.parametrize("field,value", [("status", "CALIBRATION_NO_GO"), ("plan_variant", "visa_supervised_v2_resplit")])
def test_only_a_certified_ensemble_policy_can_be_confirmed(certified, field, value):
    if field == "status":
        certified.policy.verdict["status"] = value
    else:
        certified.policy.verdict["lifecycle_binding"]["plan_variant"] = value
    with pytest.raises(ValueError, match="certified v3"):
        confirmation._certified(Path("bundle"))


def test_a_plan_changed_after_certification_is_refused(certified):
    atomic_write_json(certified.plan_path, {"plan": 2})
    with pytest.raises(ValueError, match="changed after certification"):
        confirmation._certified(Path("bundle"))


def test_tuning_reads_development_and_only_reports_the_fresh_rows(certified, tmp_path, monkeypatch):
    ledger = tmp_path / "development_ledger.csv"
    ledger.write_text("ledger")
    tables = {"development": _table(sources=8, seed=1), "calibration": _table(sources=8, seed=2, split="calibration")}
    seen = []

    def tune(development, cost_weight):
        seen.append(set(development.protocol_split))
        return original(development, cost_weight)

    original = confirmation.tune
    monkeypatch.setattr(confirmation, "tune", tune)
    monkeypatch.setattr(confirmation, "load_voi_protocol", lambda path: SimpleNamespace(cost_weight=.05))
    monkeypatch.setattr(confirmation, "verified_ledger", lambda path, split: ({}, tables[split], ledger))
    output = tmp_path / "baselines.json"
    record = confirmation.tune_baselines(Path("bundle"), output)
    assert seen == [{"development"}]
    assert record["uses_confirmation_outcomes_for_selection"] is False
    assert record["development_ledger_sha256"] == sha256_file(ledger)
    assert set(record["report_only_references"]) == {"development_in_sample", "fresh_calibration"}
    assert json.loads(output.read_text()) == record
    standalone = confirmation.tune(tables["development"], .05)
    assert record["cascade_action_keys"] == standalone["cascade_action_keys"]


def test_cli_routes_tune_and_seal(monkeypatch, capsys):
    monkeypatch.setattr(confirmation, "tune_baselines", lambda certified, output: {"stage": "tune"})
    monkeypatch.setattr(confirmation, "seal", lambda *args: {"stage": "seal"})
    monkeypatch.setattr(confirmation, "confirm", lambda seal, output: {"stage": "confirm"})
    for stage, extra in (("tune", []), ("seal", []), ("confirm", ["--authorize-confirmation"])):
        assert confirmation.main([stage, *extra]) == 0
        assert json.loads(capsys.readouterr().out) == {"stage": stage}
