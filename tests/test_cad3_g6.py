"""g6 keeps g5 and fits two review thresholds by the pre-registered rule: t_N on the escape bound first, then t_A."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta

from activevision.decision import selective_exact
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g5 as g5
from activevision.experiments import cad3_g6 as g6


def _cp(errors, n, delta=.05):
    """The one-sided Clopper-Pearson upper bound, computed here from scipy's beta directly."""
    return 1. if errors == n else float(beta.ppf(1 - delta, errors + 1, n - errors))


def _data(*groups):
    """Captures from (count, label, call, uncertainty) groups."""
    y, pred, u = [], [], []
    for count, label, call, uncertainty in groups:
        y += [label] * count
        pred += [call] * count
        u += [uncertainty] * count
    return np.array(y), np.array(pred), np.array(u, dtype=float)


def _random(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n) < 1 / 3).astype(int)
    u = rng.uniform(0, .5, size=n)
    wrong = rng.uniform(size=n) < .6 * u  # less sure calls are wrong more often
    return y, np.where(wrong, 1 - y, y), u


def _exploration():
    path = g1.ROOT / "scripts/exploration/cad3_g6/escape_tradeoff.py"
    spec = importlib.util.spec_from_file_location("g6_escape_tradeoff", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the grid, the targets and the bound -------------------------------------------------------

def test_the_grid_targets_and_delta_are_the_pre_registered_ones():
    assert g6.GRID == selective_exact.THRESHOLD_GRID
    assert len(g6.GRID) == 50 and g6.GRID[0] == .01 and g6.GRID[-1] == .50
    assert np.allclose(np.diff(g6.GRID), .01)
    assert (g6.ESCAPE_TARGET, g6.REVIEW_TARGET, g6.DELTA) == (.10, .085, .05)
    assert (g6.REVIEW_TARGET, g6.DELTA) == (g5.REVIEW_TARGET, g5.DELTA)
    fitted = g6.fit_thresholds(*_random())
    assert fitted["grid"] == list(g6.GRID)
    assert (fitted["escape_target"], fitted["review_target"], fitted["delta"]) == (.10, .085, .05)


def test_a_grid_that_is_not_strictly_increasing_is_refused():
    y, pred, u = _random(300)
    for grid in ((.02, .01), (.01, .01, .02), ()):
        with pytest.raises(ValueError, match="strictly increasing"):
            g6.fit_thresholds(y, pred, u, grid=grid)
    fitted = g6.fit_thresholds(y, pred, u, escape_target=.9, review_target=.9, grid=(.1, .3))
    assert [t["threshold"] for t in fitted["tested_normal"]] == [.1, .3] and fitted["t_normal"] == .3


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="one value per capture"):
        g6.fit_thresholds([0, 1], [0], [.1, .2])
    with pytest.raises(ValueError, match="0 \\(NORMAL\\) or 1"):
        g6.fit_thresholds([0, 2], [0, 1], [.1, .2])
    with pytest.raises(ValueError, match="missing"):
        g6.fit_thresholds([0, 1], [0, 1], [.1, np.nan])
    with pytest.raises(ValueError, match="no anomalous captures"):
        g6.fit_thresholds([0, 0], [0, 1], [.1, .2])


def test_the_review_step_treats_each_call_by_its_own_threshold_inclusively():
    pred = np.array([0, 0, 1, 1])
    u = np.array([.1, .11, .2, .21])
    assert g6.automatic(pred, u, .1, .2).tolist() == [True, False, True, False]
    assert g6.automatic(pred, u, .2, .1).tolist() == [True, True, False, False]


def test_calls_read_g5s_decision_back_from_its_applied_outcomes():
    applied = pd.DataFrame({"label": [0, 0, 1, 1], "final_correct": [1, 0, 1, 0], "final_conf": [.9, .8, .7, .6]})
    y, pred, u = g6.calls(applied)
    assert y.tolist() == [0, 0, 1, 1] and pred.tolist() == [0, 1, 1, 0]
    assert np.allclose(u, [.1, .2, .3, .4])


def test_the_escape_bound_is_clopper_pearson_over_all_anomalous_captures():
    # 60 anomalous captures: escapes (anomalous called NORMAL) at uncertainty 0.025 and 0.065; the other 58 are
    # ANOMALOUS calls, most of them too unsure to be automatic, which must not shrink the denominator.
    y, pred, u = _data((1, 1, 0, .025), (1, 1, 0, .065), (8, 1, 1, .0), (50, 1, 1, .9), (120, 0, 0, .0))
    fitted = g6.fit_thresholds(y, pred, u)
    escapes = [0, 0, 1, 1, 1, 1, 2]  # at 0.01 .. 0.07; the bound with 2 of 60 is 0.101, above 0.10
    assert [t["threshold"] for t in fitted["tested_normal"]] == list(g6.GRID[:7])
    assert [t["escapes"] for t in fitted["tested_normal"]] == escapes
    assert {t["anomalous"] for t in fitted["tested_normal"]} == {60}
    assert [t["escape_upper_bound"] for t in fitted["tested_normal"]] == pytest.approx([_cp(e, 60) for e in escapes])
    assert fitted["tested_normal"][0]["escape_upper_bound"] == pytest.approx(1 - .05 ** (1 / 60))
    assert fitted["t_normal"] == .06


def test_t_normal_is_the_largest_grid_value_whose_escape_bound_meets_the_target():
    for seed in range(5):
        y, pred, u = _random(seed=seed)
        for target in (.03, .05, .10, .2):
            fitted = g6.fit_thresholds(y, pred, u, escape_target=target)
            passing = [t for t in g6.GRID if _cp(int(((pred == 0) & (y == 1) & (u <= t)).sum()), int(y.sum())) <= target]
            assert fitted["t_normal"] == (max(passing) if passing else None)


def test_t_normal_comes_first_and_t_anomalous_is_tested_with_it_fixed():
    y, pred, u = _random(seed=3)
    fitted = g6.fit_thresholds(y, pred, u)
    t_n = fitted["t_normal"]
    assert fitted["status"] == g6.PASS and t_n is not None and fitted["t_anomalous"] is not None
    # t_N never sees the review target, nor the ANOMALOUS calls' uncertainties
    loose = g6.fit_thresholds(y, pred, u, review_target=.9)
    assert (loose["t_normal"], loose["tested_normal"]) == (t_n, fitted["tested_normal"])
    shuffled = np.where(pred == 1, np.random.default_rng(0).permutation(u), u)
    assert g6.fit_thresholds(y, pred, shuffled)["t_normal"] == t_n
    # each t_A is bounded on all automatic decisions, the NORMAL calls automatic at the fitted t_N included
    for entry in fitted["tested_anomalous"]:
        auto = ((pred == 0) & (u <= t_n)) | ((pred == 1) & (u <= entry["threshold"]))
        assert entry["automatic"] == int(auto.sum())
        assert entry["errors"] == int((auto & (pred != y)).sum())
        assert entry["risk_upper_bound"] == pytest.approx(_cp(entry["errors"], entry["automatic"]))
    assert all(e["risk_upper_bound"] <= .085 for e in fitted["tested_anomalous"][:-1])
    # a looser escape target lets more escapes through: a larger t_N, and t_A is then tested on more NORMAL calls
    looser = g6.fit_thresholds(y, pred, u, escape_target=.3)
    assert looser["t_normal"] > t_n
    assert looser["tested_anomalous"][0]["automatic"] > fitted["tested_anomalous"][0]["automatic"]


def test_t_anomalous_stops_at_the_first_bound_above_the_review_target():
    # No escapes, so t_N is 0.50. Ten false alarms at 0.105 push the automatic error bound above 0.085 at 0.11;
    # 200 correct ANOMALOUS calls at 0.205 bring it back under from 0.21, but the scan has stopped.
    y, pred, u = _data((100, 0, 0, .0), (60, 1, 1, .0), (10, 0, 1, .105), (200, 1, 1, .205))
    fitted = g6.fit_thresholds(y, pred, u)
    assert fitted["t_normal"] == .50 and fitted["t_anomalous"] == .10 and fitted["status"] == g6.PASS
    last = fitted["tested_anomalous"][-1]
    assert (last["threshold"], last["automatic"], last["errors"]) == (.11, 170, 10)
    assert last["risk_upper_bound"] == pytest.approx(_cp(10, 170)) and last["risk_upper_bound"] > .085
    assert fitted["report_only_largest_passing_t_anomalous"] == .50


def test_calibration_fails_and_stops_when_no_t_normal_meets_the_target():
    y, pred, u = _data((60, 1, 0, .0), (100, 0, 0, .0))  # every anomalous capture is an escape at 0.01
    fitted = g6.fit_thresholds(y, pred, u)
    assert fitted["status"] == g6.FAIL and "no t_N" in fitted["reason"]
    assert fitted["t_normal"] is None and fitted["t_anomalous"] is None
    assert len(fitted["tested_normal"]) == 1 and fitted["tested_anomalous"] == []


def test_g6_also_stops_when_t_normal_exists_and_no_t_anomalous_does():
    y, pred, u = _data((60, 1, 1, .0), (100, 0, 1, .0))  # no escapes; every NORMAL part is a false alarm
    fitted = g6.fit_thresholds(y, pred, u)
    assert fitted["t_normal"] == .50 and fitted["t_anomalous"] is None
    assert fitted["status"] == g6.FAIL and "no t_A" in fitted["reason"]


def test_a_t_anomalous_point_with_nothing_automatic_is_skipped():
    y, pred, u = _data((60, 1, 1, .055), (100, 0, 1, .3))  # no NORMAL calls; nothing automatic below 0.055
    fitted = g6.fit_thresholds(y, pred, u)
    assert fitted["tested_anomalous"][0]["threshold"] == .06 and fitted["t_anomalous"] == .29


def test_the_rule_is_the_one_the_g6_exploration_applied():
    exploration = _exploration()
    assert exploration.DELTA == g6.DELTA and exploration.THRESHOLD_GRID == g6.GRID
    for seed in range(4):
        y, pred, u = _random(seed=seed)
        for target in (.02, .05, .075, .10, .2):
            fitted = g6.fit_thresholds(y, pred, u, escape_target=target)
            assert (fitted["t_normal"], fitted["t_anomalous"]) == exploration.fit(y, pred, u, target)
            if fitted["status"] == g6.PASS:
                ours = g6.measures(y, pred, u, fitted["t_normal"], fitted["t_anomalous"])
                theirs = exploration.measures(y, pred, u, fitted["t_normal"], fitted["t_anomalous"])
                assert {k: ours[k] for k in theirs} == pytest.approx(theirs)


def test_measures_count_escapes_over_all_anomalous_captures():
    y, pred, u = _data((5, 1, 0, .05), (5, 1, 0, .3), (10, 1, 1, .0), (20, 0, 0, .0), (4, 0, 1, .0))
    m = g6.measures(y, pred, u, .1, .1)
    assert (m["states"], m["anomalous"], m["automatic"], m["errors"], m["escapes"]) == (44, 20, 39, 9, 5)
    assert m["escape_rate"] == .25 and m["coverage"] == pytest.approx(39 / 44)
    assert m["missed_among_automatic_anomalous"] == pytest.approx(5 / 15)
    assert m["false_alarm_among_automatic_normal_parts"] == pytest.approx(4 / 24)


# --- stages -------------------------------------------------------------------------------------------

def _sha(path):
    from activevision.artifacts import sha256_file
    return sha256_file(path)


class _Policy:
    model = None

    def __init__(self, applied):
        self.applied = applied

    def apply(self, w, costs):
        return self.applied


def _fake_g5(tmp_path, monkeypatch, y, pred, u, threshold=.16):
    """g5's sealed pieces as files and stand-ins, so the fit and seal stages run without g4's ledgers."""
    g5_policy = tmp_path / "g5_policy"
    g5_policy.mkdir()
    for name in ("policy.json", "policy.joblib"):
        (g5_policy / name).write_text(name)
    ledger, g5_plan, g5_seal = tmp_path / "calibration_ledger.csv", tmp_path / "g5_plan.json", tmp_path / "g5_seal.json"
    for path in (ledger, g5_plan, g5_seal):
        path.write_text(path.name)
    (g5_policy / "review.json").write_text(json.dumps({"calibration_ledger_sha256": _sha(ledger)}))
    one = g6.measures(y, pred, u, threshold, threshold)
    files = {"policy": g5_policy / "policy.json", "policy_bundle": g5_policy / "policy.joblib",
             "calibration_ledger": ledger, "plan": g5_plan}
    sealed = {"files": {k: {"path": str(p), "sha256": _sha(p)} for k, p in files.items()},
              "review_threshold": {"threshold": threshold, "accepted": one["automatic"],
                                   "empirical_risk": one["errors"] / one["automatic"]},
              "table": {"clean": ["none", "none", .8]}, "cascade": ["none", "none", .6]}
    plan = {"bindings": {"g5_seal": {"path": str(g5_seal), "sha256": _sha(g5_seal)},
                         **{f"g5_{k}": v for k, v in sealed["files"].items()}}}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    applied = pd.DataFrame({"source_sha256": [f"s{i // 3}" for i in range(len(y))], "label": y,
                            "final_correct": (pred == y).astype(int), "final_conf": 1 - u})
    monkeypatch.setattr(g6, "verify", lambda path: (json.loads(plan_path.read_text()), sealed))
    monkeypatch.setattr(g5, "load_policy", lambda d: ({"costs": {}}, {"policy": _Policy(applied)}, {}, {}))
    monkeypatch.setattr(g5, "_ready", lambda path, split: (None, None, applied))
    monkeypatch.setattr(g5, "prepare", lambda raw, maps, shifts: raw)
    monkeypatch.setattr(g3, "check_recogniser", lambda model, w: None)
    return plan_path, sealed


def test_fit_writes_the_two_thresholds_once_and_seal_binds_them(tmp_path, monkeypatch):
    y, pred, u = _random(seed=1)
    plan_path, sealed = _fake_g5(tmp_path, monkeypatch, y, pred, u)
    record = g6.fit(plan_path, tmp_path / "policy")
    expected = g6.fit_thresholds(y, pred, u)
    assert record["status"] == g6.PASS
    assert (record["t_normal"], record["t_anomalous"]) == (expected["t_normal"], expected["t_anomalous"])
    assert json.loads((tmp_path / "policy" / "policy.json").read_text())["t_anomalous"] == expected["t_anomalous"]
    assert record["calibration"]["states"] == len(y) and record["calibration"]["anomalous"] == int(y.sum())
    assert record["plan_sha256"] == _sha(plan_path) and record["holdout_rows_used"] == 0
    assert record["report_only_in_sample"]["g6"] == g6.measures(y, pred, u, expected["t_normal"],
                                                                expected["t_anomalous"])
    with pytest.raises(FileExistsError, match="fitted once"):
        g6.fit(plan_path, tmp_path / "policy")

    data = g6.seal(plan_path, tmp_path / "policy", tmp_path / "seal.json")
    assert data["thresholds"] == {"t_normal": expected["t_normal"], "t_anomalous": expected["t_anomalous"]}
    assert data["files"]["policy"]["sha256"] == _sha(tmp_path / "policy" / "policy.json")
    assert data["files"]["g5_seal"]["sha256"] == _sha(tmp_path / "g5_seal.json")
    assert data["table"] == sealed["table"] and not data["confirmation_evaluated"]
    assert not set(g6.HOLDOUT_FILES) & {k.removeprefix("g5_") for k in data["files"]}
    assert g6.load_seal(tmp_path / "seal.json")["thresholds"] == data["thresholds"]
    with pytest.raises(FileExistsError, match="written once"):
        g6.seal(plan_path, tmp_path / "policy", tmp_path / "seal.json")
    (tmp_path / "g5_policy" / "policy.joblib").write_text("refitted")
    with pytest.raises(ValueError, match="sealed file changed: g5_policy_bundle"):
        g6.load_seal(tmp_path / "seal.json")


def test_fit_refuses_another_ledger_or_one_where_g5s_threshold_does_not_reproduce(tmp_path, monkeypatch):
    y, pred, u = _random(seed=2)
    plan_path, sealed = _fake_g5(tmp_path, monkeypatch, y, pred, u)
    sealed["review_threshold"]["accepted"] += 1
    with pytest.raises(ValueError, match="does not reproduce"):
        g6.fit(plan_path, tmp_path / "policy")
    (tmp_path / "calibration_ledger.csv").write_text("another ledger")
    with pytest.raises(ValueError, match="not the calibration ledger"):
        g6.fit(plan_path, tmp_path / "policy")
    assert not (tmp_path / "policy").exists()


def test_a_failed_calibration_is_recorded_and_never_sealed(tmp_path, monkeypatch):
    y, pred, u = _data((60, 1, 0, .0), (100, 0, 0, .0))
    plan_path, _ = _fake_g5(tmp_path, monkeypatch, y, pred, u)
    record = g6.fit(plan_path, tmp_path / "policy")
    assert record["status"] == g6.FAIL and record["report_only_in_sample"]["g6"] is None
    with pytest.raises(ValueError, match="calibration failed"):
        g6.seal(plan_path, tmp_path / "policy", tmp_path / "seal.json")
    assert not (tmp_path / "seal.json").exists()


def test_the_plan_is_frozen_once(tmp_path):
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(FileExistsError, match="frozen once"):
        g6.write_plan(tmp_path)


def test_verify_refuses_a_changed_binding_another_plan_or_changed_provenance(tmp_path):
    bound = tmp_path / "policy.json"
    bound.write_text("{}")
    plan = {"schema": g6.PLAN_SCHEMA, "provenance": g6._provenance(),
            "bindings": {"g5_policy": {"path": str(bound), "sha256": _sha(bound)},
                         "spec": {"path": str(bound), "sha256": "later notes are allowed"}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    bound.write_text('{"table": {}}')
    with pytest.raises(ValueError, match="bound g5_policy changed"):
        g6.verify(tmp_path / "plan.json")
    (tmp_path / "other.json").write_text(json.dumps({**plan, "schema": g5.PLAN_SCHEMA}))
    with pytest.raises(ValueError, match="not a g6 plan"):
        g6.verify(tmp_path / "other.json")
    (tmp_path / "moved.json").write_text(json.dumps({**plan, "bindings": {}, "provenance": {"x.py": "0"}}))
    with pytest.raises(ValueError, match="provenance"):
        g6.verify(tmp_path / "moved.json")


def test_g6_binds_its_exploration_script_and_g5s_implementation():
    assert set(g6._provenance()) == {"escape_tradeoff.py"}
    assert set(g6._implementation()) == set(g5._implementation()) | {"g6"}
    assert g6._implementation()["g6"] == _sha(g1.ROOT / "src/activevision/experiments/cad3_g6.py")


@pytest.mark.skipif(not (g1.ROOT / g6.SEAL).exists(), reason="g6 seal not present")
def test_the_g6_seal_binds_g5s_seal_and_the_fitted_thresholds():
    data = g6.load_seal(g1.ROOT / g6.SEAL)
    fitted = json.loads((g1.ROOT / g6.POLICY / "policy.json").read_text())
    assert fitted["status"] == g6.PASS and fitted["holdout_rows_used"] == 0
    assert data["thresholds"] == {"t_normal": fitted["t_normal"], "t_anomalous": fitted["t_anomalous"]}
    assert data["thresholds"]["t_normal"] in g6.GRID and data["thresholds"]["t_anomalous"] in g6.GRID
    assert data["files"]["g5_seal"]["sha256"] == _sha(g1.ROOT / g5.SEAL)
    assert not set(g6.HOLDOUT_FILES) & {k.removeprefix("g5_") for k in data["files"]}
    assert fitted["calibration"]["states"] == 2520 and not data["confirmation_evaluated"]
