"""MPDD g5 is g5's design refitted on MPDD: with its two departures switched off it must give g5's record exactly,
cross-fitting must never score a state with a shift fitted on it, and the stop rules must behave as pre-registered."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate
from activevision.experiments import cad3_g4 as g4
from activevision.experiments import cad3_g5 as g5
from activevision.experiments import mpdd_g5 as mg
from activevision.experiments import mpdd_m1 as m1

R128 = {"classical:clahe": .06, "classical:unsharp": .05, "classical:bilateral": .08, "classical:default": .19}
R512 = {"classical:clahe": .9, "classical:unsharp": .7, "classical:bilateral": 1.2, "classical:default": 2.8}
COSTS = {"restoration": {**{f"{r}@{g3.LOOK}": p for r, p in R128.items()},
                         **{f"{r}@{g3.SECOND}": p for r, p in R512.items()},
                         **{f"{r}@{s}": .5 for r in (g3.LEARNED, g5.LEARNED) for s in g3.SIZES}},
         "second_pass": 1.0, "gate": .1}
MIX = 84 / 297


def _shas(n, tag="s"):
    return [hashlib.sha256(f"{tag}{i}".encode()).hexdigest() for i in range(n)]


def _ledger(split="development", per_category=10, seed=0, categories=mg.CATEGORIES):
    """Raw ledger rows; the axis is written into v2_p50 so a key model can read it back."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in categories:
        for i, sha in enumerate(_shas(per_category, f"{c}-{split}-")):
            label = int(i % 3 == 0)
            for axis, severity in g4.conditions(sha):
                row = {"state_id": g1.state_id(sha, axis, severity), "source_sha256": sha, "category": c,
                       "split": split, "axis": axis, "severity": severity, "label": label,
                       **{s: float(rng.uniform()) for s in gate.STATISTICS}}
                row["v2_p50"] = float(g4.AXES.index(axis))
                for r in g3.RESTORATIONS:
                    for size in g3.SIZES:
                        row[f"{r}@{size}|clean"] = float(np.clip(.45 + .2 * label + rng.normal(0, .25), .01, .99))
                rows.append(row)
    return pd.DataFrame(rows, columns=g4.ledger_columns())


class _AxisModel:
    """Reads the axis back from v2_p50, like a perfect recogniser."""

    def predict(self, x):
        return np.array([g4.AXES[int(v)] for v in np.asarray(x)[:, gate.STATISTICS.index("v2_p50")]], dtype=object)


def _rules():
    from activevision.decision.protocol import load_voi_protocol
    return load_voi_protocol(g1.ROOT / g1.PROTOCOL).go_no_go


# --- pools ------------------------------------------------------------------------------

def test_expected_sizes_follow_m1s_share_rule_and_the_spec_totals():
    for category, pools in mg.EXPECTED.items():
        for y in (0, 1):
            n = sum(pools[p][y] for p in ("holdout", *mg.POOLS))
            start = 0
            for pool in m1.POOLS:
                assert pools[pool][y] == m1.share_count(m1.SHARES[pool][y], n), (category, pool, y)
                start += pools[pool][y]
            rest = n - start
            assert pools["val"][y] == max(2, rest // 5) and pools["train"][y] == rest - pools["val"][y]
    totals = {p: [sum(mg.EXPECTED[c][p][y] for c in mg.CATEGORIES) for y in (0, 1)] for p in ("holdout", *mg.POOLS)}
    assert totals["holdout"] == [213, 84] and sum(totals["calibration"]) == 149
    assert sum(totals["development"]) == 285 and sum(totals["val"]) == 122 and sum(totals["train"]) == 493


def _fake_m1_plan():
    categories, reserved = {}, []
    for c in mg.CATEGORIES:
        categories[c] = {}
        for pool in mg.POOLS:
            rows = []
            for y in (0, 1):
                rows += [{"path": f"{c}/{pool}/{y}/{i}.png", "source_sha256": sha, "label": y, "category": c}
                         for i, sha in enumerate(_shas(mg.EXPECTED[c][pool][y], f"{c}{pool}{y}"))]
            categories[c][pool] = rows
        reserved += [h for y in (0, 1) for h in _shas(mg.EXPECTED[c]["holdout"][y], f"{c}holdout{y}")]
    counts = {c: {p: {"normal": mg.EXPECTED[c][p][0], "anomalous": mg.EXPECTED[c][p][1]} for p in mg.POOLS}
              for c in mg.CATEGORIES}
    return {"categories": categories, "counts": counts, "holdout_counts": {"normal": 213, "anomalous": 84},
            "reserved_confirmation_hashes": reserved, "holdout_mix": 84 / 297}


def test_counts_are_checked_against_m1s_plan():
    plan = _fake_m1_plan()
    mg.check_counts(plan)
    plan["counts"]["connector"]["val"]["anomalous"] = 3
    with pytest.raises(ValueError):
        mg.check_counts(plan)
    plan = _fake_m1_plan()
    plan["reserved_confirmation_hashes"].pop()
    with pytest.raises(ValueError):
        mg.check_counts(plan)


def test_pools_are_m1s_pools_without_the_audits_exclusions():
    plan = _fake_m1_plan()
    split = mg.pools(plan)
    assert all(split[c][p] == plan["categories"][c][p] for c in mg.CATEGORIES for p in mg.POOLS)
    dropped = plan["categories"]["tubes"]["development"][0]["source_sha256"]
    split = mg.pools(plan, {dropped})
    assert dropped not in {r["source_sha256"] for r in split["tubes"]["development"]}
    assert len(split["tubes"]["development"]) == len(plan["categories"]["tubes"]["development"]) - 1
    where = mg.pool_of(plan)
    assert len(where) == 297 + 149 + 285 + 122 + 493
    assert sum(v == "holdout" for v in where.values()) == 297
    plan["categories"]["tubes"]["val"].append(plan["categories"]["tubes"]["train"][0])
    with pytest.raises(ValueError):
        mg.pool_of(plan)


def test_severity_draws_are_fixed_and_balanced():
    shas = _shas(3000, "balance")
    for axis in g4.FAULTS:
        draws = [g4.severity(axis, s) for s in shas]
        assert draws == [g4.severity(axis, s) for s in shas]
        shares = np.bincount(draws, minlength=6)[3:] / len(draws)
        assert np.all(np.abs(shares - 1 / 3) < .03)
    assert all(g4.conditions(s)[0] == ("clean", 0) and len(g4.conditions(s)) == 3 for s in shas[:50])


# --- audit ------------------------------------------------------------------------------

def _facts(category, label, size, pool="development", dhash=None, tag=""):
    sha = hashlib.sha256(f"{category}{label}{size}{pool}{tag}".encode()).hexdigest()
    return {"path": f"{category}/{sha}.png", "category": category, "label": label, "source_sha256": sha,
            "width": size[0], "height": size[1], "dhash": dhash or sha, "pool": pool}


def test_audit_keeps_the_modal_size_only_where_labels_differ_and_records_near_copies():
    rows = [_facts("a", y, (1024, 1024), "holdout", tag=str(i)) for y in (0, 1) for i in range(3)]
    rows += [_facts("b", 0, (1024, 1024), tag=str(i)) for i in range(4)]
    rows += [_facts("b", 1, (1024, 1024), tag="x"), _facts("b", 1, (900, 900), tag="y")]
    rows += [_facts("c", y, s, tag=str(y)) for y in (0, 1) for s in ((1024, 1024), (800, 800))]
    rows.append(_facts("c", 0, (1024, 1024), "val", dhash=rows[0]["dhash"], tag="copy"))
    result = mg.audit_rules(rows, min_sources=6)
    assert result["status"] == "AUDIT_PASS"
    assert set(result["excluded"]) == {rows[11]["source_sha256"]}  # b's 900 px anomaly; c's sizes match by label
    assert result["sizes"]["b"]["kept"] == "1024x1024" and result["sizes"]["a"]["kept"] == "all"
    assert result["near_copy_sources"] == 2 and result["near_copies_across_pools"] == 1
    assert result["holdout_sources"] == 6 and result["holdout_mix"] == .5
    assert mg.audit_rules(rows, min_sources=7)["status"] == "AUDIT_NO_GO"
    assert mg.audit_rules([*rows, _facts("a", 0, (500, 1024))], min_sources=6)["status"] == "AUDIT_STOPPED"


# --- shifts and cross-fitting -----------------------------------------------------------------

def test_validation_only_shifts_are_g4s_and_g5s():
    validation = _ledger("validation", 6, 0, g4.CATEGORIES)
    maps, fusion = mg.fit_shifts([validation], 1 / 3, g4.CATEGORIES)
    assert maps == g4.recalibration_maps(validation, 1 / 3)
    assert fusion == g5.fusion_shifts(g3.recalibrated(validation, maps), 1 / 3)


@pytest.mark.slow
def test_without_its_departures_the_record_is_g5s():
    validation = _ledger("validation", 9, 1, g4.CATEGORIES)
    development = _ledger("development", 9, 2, g4.CATEGORIES)
    model = _AxisModel()
    record = mg.development_record(validation, development, model, COSTS, 1 / 3, categories=g4.CATEGORIES,
                                   review_target=g5.REVIEW_TARGET, cross_fit=False, bootstrap_rule=False)
    maps = g4.recalibration_maps(validation, 1 / 3)
    fusion = g5.fusion_shifts(g3.recalibrated(validation, maps), 1 / 3)
    expected = g5.development_record(g5.prepare(development, maps, fusion), model, COSTS, 1 / 3)
    assert json.dumps(record, sort_keys=True, default=str) == json.dumps(expected, sort_keys=True, default=str)


def test_cross_fitting_never_scores_a_state_with_a_shift_fitted_on_it():
    validation, development = _ledger("validation", 10, 3), _ledger("development", 10, 4)
    model = _AxisModel()
    oof, shifts = mg.cross_fitted(validation, development, model, COSTS, MIX)
    splits = mg.fold_splits(development)
    ledger = oof["ledger"].set_index("state_id")
    for k, (inside, held) in enumerate(splits):
        scored = development.iloc[held]
        assert set(shifts[k]["scored_sources"]) == set(scored.source_sha256)
        assert not set(scored.source_sha256) & set(development.iloc[inside].source_sha256)
        maps, fusion = mg.fit_shifts([validation, development.iloc[inside]], MIX)
        assert shifts[k]["maps"] == maps and shifts[k]["fusion"] == fusion
        expected = g5.prepare(scored, maps, fusion).set_index("state_id")
        column = f"{g5.LEARNED}@{g3.LOOK}|prob"
        assert np.allclose(ledger.loc[expected.index, column], expected[column])
    # Moving fold 0's states moves the other folds' shifts and never fold 0's own.
    moved = development.copy()
    looks = [c for c in moved if c.endswith("|clean")]
    moved.loc[moved.index[splits[0][1]], looks] = .99
    _, again = mg.cross_fitted(validation, moved, model, COSTS, MIX)
    assert again[0]["maps"] == shifts[0]["maps"] and again[0]["fusion"] == shifts[0]["fusion"]
    assert any(again[k]["maps"] != shifts[k]["maps"] for k in range(1, len(splits)))


def test_development_record_reports_both_fold_rules_and_bootstraps():
    validation, development = _ledger("validation", 10, 5), _ledger("development", 10, 6)
    record, parts = mg.development_record(validation, development, _AxisModel(), COSTS, MIX, details=True)
    assert set(record["loco_bounds"]) == set(mg.CATEGORIES)
    assert record["rules"]["leave_one_category_out"] == all(b["passed"] for b in record["loco_bounds"].values())
    assert "report_only_point_rule_leave_one_category_out" in record
    assert len(parts["ledger"]) == len(development) and len(parts["shifts"]) == mg.FOLDS
    sizes = {c: [6, 3] for c in mg.CATEGORIES}
    forecast = mg.development_bootstrap(parts["ledger"], parts["oof"]["policy"], parts["loco"], COSTS, sizes, draws=50)
    assert 0 <= forecast["p_joint_after_g4_falls"] <= forecast["p_joint"] <= 1
    assert set(forecast["p_each_fold"]) == set(mg.CATEGORIES)


# --- stop rules -----------------------------------------------------------------------------

def _applied(utilities, labels):
    shas = _shas(len(utilities), "fold")
    return pd.DataFrame({"state_id": [f"{s}:{k}" for s in shas for k in range(3)],
                         "source_sha256": [s for s in shas for _ in range(3)],
                         "label": [y for y in labels for _ in range(3)],
                         "utility": [u for u in utilities for _ in range(3)]})


def test_fold_rule_fails_a_clearly_negative_fold_and_passes_a_clearly_positive_one():
    rng = np.random.default_rng(0)
    labels = [int(i % 4 == 0) for i in range(40)]
    negative = mg.fold_bound(_applied(-.1 + rng.normal(0, .05, 40), labels), .015, 0)
    positive = mg.fold_bound(_applied(.1 + rng.normal(0, .05, 40), labels), .015, 0)
    assert not negative["passed"] and positive["passed"]
    assert negative["upper_95"] >= negative["point"] - 1e-12
    # A noisy fold whose point estimate is below the bar but whose bound is not passes; that is the rule.
    noisy = mg.fold_bound(_applied(.005 + rng.normal(0, .3, 40), labels), .015, 0)
    assert noisy["upper_95"] > noisy["point"]
    # Normal and anomalous sources are resampled separately: a label-only utility never varies.
    fixed = mg.fold_bound(_applied([float(y) for y in labels], labels), .015, 0)
    assert fixed["upper_95"] == pytest.approx(10 / 40) and fixed["interval_90"][0] == pytest.approx(10 / 40)


def _metrics(**changes):
    metrics = {"mean_stop_correct": .8, "gain_over_stop": .05, "harmful_action_rate": .03,
               "restoration_harm_reduction": .5, "restoration_rate": .2, "min_restorations_per_category": 20,
               "cascade_gain_over_stop": .02, "sequential_oracle_gain": .1, "sources": 149,
               "restoration_useful": True}
    return {**metrics, **changes}


def test_screen_drops_the_source_count_and_judges_folds_by_their_bound():
    rules = _rules()
    risk = {"supported": True, "evaluation_selective_risk": .05, "evaluation_coverage": .6}
    folds = {c: .03 for c in mg.CATEGORIES}
    folds["connector"] = .0
    bounds = {c: {"upper_95": .05} for c in mg.CATEGORIES}
    bounds["connector"] = {"upper_95": .02}
    result = mg.screen_decision(_metrics(), folds, bounds, risk, rules)
    names = {c["name"] for c in result["checks"]}
    assert result["status"] == mg.SCREEN_PASS and "confirmation_sources" not in names
    assert not names & {"test_selective_risk", "test_coverage"}
    gate_result = mg.verdict(_metrics(sources=297), folds, risk, rules, g1.MIN_SOURCES)
    assert not {c["name"]: c for c in gate_result["checks"]}["category_heldout_folds"]["passed"]
    bounds["connector"] = {"upper_95": .005}
    assert mg.screen_decision(_metrics(), folds, bounds, risk, rules)["failed"] == ["category_heldout_folds"]
    assert mg.screen_decision(_metrics(gain_over_stop=.005), {c: .03 for c in mg.CATEGORIES},
                              {c: {"upper_95": .05} for c in mg.CATEGORIES}, risk, rules)["status"] == mg.SCREEN_NO_GO


def test_the_gate_keeps_every_frozen_check_and_the_source_count():
    rules = _rules()
    risk = {"supported": True, "evaluation_selective_risk": .05, "evaluation_coverage": .6}
    result = mg.verdict(_metrics(sources=297), {c: .03 for c in mg.CATEGORIES}, risk, rules, g1.MIN_SOURCES)
    assert result["status"] == "MPDD_G5_RESEARCH_AND_DEPLOYMENT_GO" and len(result["checks"]) == 11
    assert result["risk_interpretation"] == "measured_on_mpdd_holdout_not_other_datasets"
    short = mg.verdict(_metrics(sources=249), {c: .03 for c in mg.CATEGORIES}, risk, rules, g1.MIN_SOURCES)
    assert not short["inspection_passed"]


def test_escape_rate_counts_accepted_anomalous_misses():
    from activevision.decision.selective import SelectiveThreshold
    threshold = SelectiveThreshold(.2, .1, .05, .09, .6, 300, 447, .05).as_dict()
    applied = pd.DataFrame({"label": [1, 1, 1, 0], "final_correct": [0, 0, 1, 0], "final_conf": [.9, .7, .9, .9]})
    assert mg.escape_rate(applied, threshold)["escapes"] == 1
    assert mg.escape_rate(applied, threshold)["escape_rate"] == pytest.approx(1 / 3)


# --- stages ---------------------------------------------------------------------------------

def test_stages_refuse_repeated_or_out_of_order_runs(tmp_path):
    out = tmp_path / "g"
    out.mkdir()
    (out / "plan.json").write_text("{}")
    with pytest.raises(FileExistsError):
        mg.write_plan(out)
    for name, stage in (("audit.json", mg.audit), ("costs.json", mg.costs)):
        (out / name).write_text("{}")
        with pytest.raises(FileExistsError):
            stage(out / "plan.json")
    (out / "looks.json").write_text("{}")
    with pytest.raises(FileExistsError):
        mg.train(out / "plan.json")
    (out / "looks.json").unlink()
    (out / "costs.json").unlink()
    with pytest.raises(ValueError, match="price the gate"):
        mg.train(out / "plan.json")
    with pytest.raises(ValueError, match="train the looks"):
        mg.run(out / "plan.json")
    (out / "status.json").write_text(json.dumps({"status": "MPDD_G5_DEVELOPMENT_READY"}))
    with pytest.raises(FileExistsError):
        mg.run(out / "plan.json")
    policy = tmp_path / "p"
    policy.mkdir()
    with pytest.raises(FileExistsError):
        mg.fit(out / "plan.json", policy)
    (policy / "policy.json").write_text(json.dumps({"schema": mg.POLICY_SCHEMA, "status": "DEVELOPMENT_NO_GO"}))
    with pytest.raises(ValueError, match="no chosen"):
        mg.calibrate(out / "plan.json", policy)
    (policy / "review.json").write_text(json.dumps({"status": "CALIBRATION_NO_GO"}))
    with pytest.raises(ValueError, match="calibration did not pass"):
        mg.screen(out / "plan.json", policy)
    with pytest.raises(ValueError, match="calibration did not pass"):
        mg.seal(out / "plan.json", policy, tmp_path / "seal.json")
    (policy / "review.json").write_text(json.dumps({"status": "CALIBRATION_PASS"}))
    (policy / "screen.json").write_text(json.dumps({"status": mg.SCREEN_NO_GO}))
    with pytest.raises(FileExistsError):
        mg.screen(out / "plan.json", policy)
    with pytest.raises(ValueError, match="screen did not pass"):
        mg.seal(out / "plan.json", policy, tmp_path / "seal.json")
    (tmp_path / "seal.json").write_text("{}")
    with pytest.raises(FileExistsError):
        mg.seal(out / "plan.json", policy, tmp_path / "seal.json")


def test_confirm_needs_authorisation_and_refuses_after_any_m1_or_own_attempt(tmp_path):
    with pytest.raises(ValueError, match="authorize"):
        mg.confirm(authorize=False)
    empty = tmp_path / "empty"
    assert mg.earlier_attempts([empty]) == []
    m1_registry = tmp_path / "mpdd_attempts_m1"
    m1_registry.mkdir()
    (m1_registry / "attempt-0001.json").write_text("{}")
    assert mg.earlier_attempts([m1_registry, empty]) == [str((m1_registry / "attempt-0001.json").resolve())]
    with pytest.raises(ValueError, match="first read"):
        mg.confirm(authorize=True, registries=[m1_registry, empty])
    assert mg.EARLIER_REGISTRIES == (m1.REGISTRY,) and mg.REGISTRY == Path("artifacts/mpdd_attempts_g5")


# --- real files, when present ------------------------------------------------------------------

@pytest.mark.slow
def test_on_3cads_ledgers_without_its_departures_the_record_is_g5s_sealed_one():
    """With g4's ledgers, validation-only shifts and the point-estimate rules, the reused g5 functions give the record
    g5 fitted and sealed. Needs the untracked outputs; run from the repository root that holds them."""
    selection = g5.POLICY / "selection.json"
    if not selection.exists() or not g4.RECOGNISER_TABLE.exists():
        pytest.skip("3CAD outputs are not here")
    validation = pd.read_csv(g5.BOUND_LEDGERS["validation"])
    development = pd.read_csv(g5.BOUND_LEDGERS["development"])
    saved = json.loads(selection.read_text())
    mix = float(saved["holdout_mix"])
    record = mg.development_record(validation, development, g4.recogniser(), g5.prices(), mix,
                                   categories=g4.CATEGORIES, review_target=g5.REVIEW_TARGET, cross_fit=False,
                                   bootstrap_rule=False)
    assert json.loads(json.dumps(record, default=str)) == saved["record"]
