"""g5 is g4 with task2 replaced by task2_fused; never fusing (kappa 0) must give g3's results exactly."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g2 as g2
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate
from activevision.experiments import cad3_g4 as g4
from activevision.experiments import cad3_g5 as g5

R128 = {"classical:clahe": .06, "classical:unsharp": .05, "classical:bilateral": .08, "classical:default": .19}
R512 = {"classical:clahe": .9, "classical:unsharp": .7, "classical:bilateral": 1.2, "classical:default": 2.8}
COSTS = {"restoration": {**{f"{r}@{g3.LOOK}": p for r, p in R128.items()},
                         **{f"{r}@{g3.SECOND}": p for r, p in R512.items()},
                         **{f"{r}@{s}": .5 for r in (g3.LEARNED, g5.LEARNED) for s in g3.SIZES}},
         "second_pass": 1.0, "gate": .1}
T, F = f"{g3.LEARNED}@{g3.LOOK}", f"{g5.LEARNED}@{g3.LOOK}"


def _shas(n, tag="s"):
    return [hashlib.sha256(f"{tag}{i}".encode()).hexdigest() for i in range(n)]


def _ledger(split="development", per_category=6, seed=0):
    """g4 ledger rows; the axis is written into v2_p50 so a key model can read it back."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in g4.CATEGORIES:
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


def _looks(per_category=6, seed=0):
    """Recalibrated validation and development ledgers (g4's maps) and the fusion shifts from validation."""
    validation = _ledger("validation", per_category, seed)
    maps = g4.recalibration_maps(validation, 1 / 3)
    validation = g3.recalibrated(validation, maps)
    w = g3.recalibrated(_ledger("development", per_category, seed + 1), maps)
    return validation, w, g5.fusion_shifts(validation, 1 / 3)


def _as_g3(r):
    return g3.LEARNED if r == g5.LEARNED else r


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


# --- the fused look ------------------------------------------------------------------------

def test_the_menu_replaces_task2_with_task2_fused():
    assert g5.RESTORATIONS == ("none", *g3.CLASSICAL, g5.LEARNED) and g3.LEARNED not in g5.RESTORATIONS
    assert (g5.FUSION_WEIGHT, g5.KAPPA, g5.EXTRA_PASS) == (.7, .7, 1.)
    _, w, shifts = _looks(per_category=2)
    w = g5.with_fused(w, shifts)
    with pytest.raises(ValueError, match="unknown restoration"):
        g5.pick(w, np.full(len(w), g3.LEARNED, dtype=object), g3.LOOK, "correct")


def test_the_fusion_shift_is_g3s_fit_shift_on_each_categorys_fused_validation_look():
    validation, _, shifts = _looks(per_category=9, seed=3)
    assert set(shifts) == set(g4.CATEGORIES)
    for c in g4.CATEGORIES:
        part = validation[validation.category == c]
        p = _sigmoid(.7 * g3.logit(part[f"{T}|prob"]) + .3 * g3.logit(part[f"none@{g3.LOOK}|prob"]))
        # numpy's vector log can differ by an ulp between a slice and the whole ledger, which the runner uses
        assert shifts[c] == pytest.approx(g3.fit_shift(p, part.label.to_numpy(), 1 / 3), abs=1e-12)


def test_fusion_decides_only_the_unsure_states():
    _, w0, shifts = _looks(per_category=9, seed=5)
    w = g5.with_fused(w0, shifts)
    unsure = (w0[f"{T}|conf"] < .7).to_numpy()
    assert unsure.any() and (~unsure).any()
    assert (w[f"{g5.LEARNED}|fused"].to_numpy() == unsure).all()
    q = _sigmoid(.7 * g3.logit(w0[f"{T}|prob"]) + .3 * g3.logit(w0[f"none@{g3.LOOK}|prob"])
                 - w0.category.map(shifts).to_numpy())
    assert np.allclose(w[f"{F}|prob"].to_numpy()[unsure], q[unsure])
    assert (w[f"{F}|pred"].to_numpy()[unsure] == (q[unsure] >= .5)).all()
    assert (w[f"{F}|correct"] == (w[f"{F}|pred"] == w.label)).all()
    assert np.allclose(w[f"{F}|conf"], np.maximum(w[f"{F}|prob"], 1 - w[f"{F}|prob"]))
    for field in g5.FIELDS:
        assert (w[f"{F}|{field}"].to_numpy()[~unsure] == w0[f"{T}|{field}"].to_numpy()[~unsure]).all()
        assert (w[f"{g5.LEARNED}@{g3.SECOND}|{field}"] == w0[f"{g3.LEARNED}@{g3.SECOND}|{field}"]).all()
    assert f"{F}|prob" not in w0  # the ledger itself is left alone
    with pytest.raises(ValueError, match="no fusion shift"):
        g5.with_fused(w0, {c: s for c, s in shifts.items() if c != g4.CATEGORIES[0]})


# --- kappa 0: g3's results exactly ---------------------------------------------------------

def test_never_fusing_gives_g3s_outcomes_tables_oracle_and_metrics(monkeypatch):
    _, w0, shifts = _looks(per_category=6, seed=7)
    monkeypatch.setattr(g5, "KAPPA", 0.)
    w = g5.with_fused(w0, shifts)
    assert not w[f"{g5.LEARNED}|fused"].any()
    for r, mode, tau in g3.candidates():
        theirs = g3.outcomes(w, r, mode, tau, COSTS, gate_price=.1)
        mine = g5.outcomes(w, g5.LEARNED if r == g3.LEARNED else r, mode, tau, COSTS, gate_price=.1)
        pd.testing.assert_frame_equal(mine.assign(restoration=mine.restoration.map(_as_g3)), theirs)
    assert np.array_equal(g5.oracle_utility(w, COSTS), g3.oracle_utility(w, COSTS))
    model = _AxisModel()
    theirs = g3.TablePolicy.fit(w, model, COSTS)
    mine = g5.TablePolicy.fit(w, model, COSTS)
    assert {k: (_as_g3(r), m, t) for k, (r, m, t) in mine.table.items()} == theirs.table
    applied = mine.apply(w, COSTS)
    assert g5.restoration_metrics(w, applied, COSTS) == g3.restoration_metrics(
        w, applied.assign(restoration=applied.restoration.map(_as_g3)), COSTS)
    assert g5.Fixed.fit(w, COSTS).choice == g3.Fixed.fit(w, COSTS).choice
    fixed = g5.Fixed.fit(w, COSTS, g5.RESTORATIONS).choice
    assert (_as_g3(fixed[0]), *fixed[1:]) == g3.Fixed.fit(w, COSTS, g3.RESTORATIONS).choice


def test_never_fusing_gives_g3s_development_record(monkeypatch):
    _, w0, shifts = _looks(per_category=6, seed=9)
    monkeypatch.setattr(g5, "KAPPA", 0.)
    w = g5.with_fused(w0, shifts)
    theirs = g3.development_record(w, _AxisModel(), COSTS, 1 / 3)
    mine = g5.development_record(w, _AxisModel(), COSTS, 1 / 3)
    assert mine.pop("fused_share_of_learned") == 0.
    mine["restorations_used"] = {_as_g3(k): v for k, v in mine["restorations_used"].items()}
    assert json.dumps(mine, sort_keys=True, default=str) == json.dumps(theirs, sort_keys=True, default=str)


# --- per-state prices ------------------------------------------------------------------------

def test_outcomes_charge_one_pass_where_fusion_was_used():
    _, w0, shifts = _looks(per_category=9, seed=5)
    w = g5.with_fused(w0, shifts)
    fused = w[f"{g5.LEARNED}|fused"].to_numpy(float)
    first = g5.outcomes(w, g5.LEARNED, "none", .5, COSTS, gate_price=.1)  # confidence is never below 0.5
    assert not first.reinspect.any() and np.allclose(first.cost, .1 + .5 + fused)
    assert np.allclose(first.utility, first.final_correct - first.stop_correct - g5.COST_WEIGHT * first.cost)
    again = g5.outcomes(w, g5.LEARNED, "same", 1.01, COSTS, gate_price=.1)
    assert again.reinspect.all() and np.allclose(again.cost, .1 + .5 + fused + COSTS["second_pass"])  # restored once
    assert (again.final_correct == w[f"{g5.LEARNED}@{g3.SECOND}|correct"]).all()
    clahe = g5.outcomes(w, "classical:clahe", "none", .5, COSTS)
    assert np.allclose(clahe.cost, R128["classical:clahe"])


def _frame(n=1):
    """States where STOP and every look are wrong, task2_fused used STOP's look; tests set what they need."""
    rows = []
    for i in range(n):
        row = {"state_id": f"a:{i}", "source_sha256": f"a{i}", "category": "a", "label": 0, "axis": "lowlight",
               f"{g5.LEARNED}|fused": 1}
        for r in g5.RESTORATIONS:
            for size in g3.SIZES:
                row[f"{r}@{size}|correct"], row[f"{r}@{size}|conf"] = 0, .99
        rows.append(row)
    return pd.DataFrame(rows)


def test_the_oracle_pays_the_extra_pass_on_the_fused_first_look_only():
    w = _frame()
    w[f"{F}|correct"] = 1
    assert g5.oracle_utility(w, COSTS)[0] == pytest.approx(1 - g5.COST_WEIGHT * (.5 + 1.))
    assert g5.oracle_utility(w.assign(**{f"{g5.LEARNED}|fused": 0}), COSTS)[0] == pytest.approx(1 - g5.COST_WEIGHT * .5)
    w = _frame()
    w[f"{g5.LEARNED}@{g3.SECOND}|correct"] = 1  # the restored capture's second look, without the first look
    assert g5.oracle_utility(w, COSTS)[0] == pytest.approx(1 - g5.COST_WEIGHT * (COSTS["second_pass"] + .5))
    assert g5.oracle_utility(_frame(), COSTS)[0] == 0.


def test_restoration_net_utility_pays_the_extra_pass():
    w = _frame(n=4)
    w[f"{F}|correct"] = 1
    w.loc[2:, f"{g5.LEARNED}|fused"] = 0
    applied = g5.outcomes(w, g5.LEARNED, "none", .5, COSTS)
    assert np.allclose(applied.cost, [1.5, 1.5, .5, .5])
    metrics = g5.restoration_metrics(w, applied, COSTS)
    assert metrics["selected_restoration_net_utility"] == pytest.approx(1 - g5.COST_WEIGHT * 1.)
    assert metrics["selected_restoration_helpful_rate"] == 1. and metrics["restoration_useful"]


def test_prices_are_g4s_with_task2_fused_priced_as_task2(monkeypatch):
    seen = []

    def bound(directory=None):
        seen.append(directory)
        return json.loads(json.dumps({**COSTS, "restoration": {k: v for k, v in COSTS["restoration"].items()
                                                                if not k.startswith(g5.LEARNED)}}))
    monkeypatch.setattr(g4, "prices", bound)
    p = g5.prices()
    assert seen == [g5.G4]
    assert p["restoration"] == COSTS["restoration"] and p["gate"] == COSTS["gate"]
    assert p["second_pass"] == COSTS["second_pass"]


# --- stages ----------------------------------------------------------------------------------

def test_stages_run_once_and_in_order(tmp_path):
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(FileExistsError):
        g5.write_plan(tmp_path)
    policy = tmp_path / "policy"
    policy.mkdir()
    with pytest.raises(FileExistsError):
        g5.fit(tmp_path / "plan.json", policy)
    (policy / "review.json").write_text(json.dumps({"status": "CALIBRATION_NO_GO"}))
    with pytest.raises(FileExistsError, match="fitted once"):
        g5.calibrate(tmp_path / "plan.json", policy)
    with pytest.raises(ValueError, match="calibration did not pass"):
        g5.screen(tmp_path / "plan.json", policy)
    with pytest.raises(ValueError, match="calibration did not pass"):
        g5.seal(tmp_path / "plan.json", policy, tmp_path / "seal.json")
    (policy / "review.json").write_text(json.dumps({"status": "CALIBRATION_PASS"}))
    with pytest.raises(ValueError, match="screen did not pass"):
        g5.seal(tmp_path / "plan.json", policy, tmp_path / "seal.json")
    (policy / "screen.json").write_text(json.dumps({"status": g5.SCREEN_NO_GO}))
    with pytest.raises(ValueError, match="screen did not pass"):
        g5.seal(tmp_path / "plan.json", policy, tmp_path / "seal.json")
    with pytest.raises(FileExistsError, match="screen runs once"):
        g5.screen(tmp_path / "plan.json", policy)
    assert not (tmp_path / "seal.json").exists()
    (tmp_path / "seal.json").write_text("{}")
    with pytest.raises(FileExistsError, match="written once"):
        g5.seal(tmp_path / "plan.json", policy, tmp_path / "seal.json")
    with pytest.raises(ValueError, match="authorize-confirmation"):
        g5.confirm(authorize=False)


def test_confirm_refuses_when_g4_or_an_earlier_design_recorded_an_attempt(tmp_path, monkeypatch):
    assert g5.EARLIER_REGISTRIES == (g1.REGISTRY, g2.REGISTRY, g3.REGISTRY, g4.REGISTRY)
    assert g5.REGISTRY not in g5.EARLIER_REGISTRIES
    for name in ("cad3_attempts_g3", "cad3_attempts_g4"):
        earlier = tmp_path / name
        earlier.mkdir()
        monkeypatch.setattr(g5, "EARLIER_REGISTRIES", (tmp_path / "none", earlier))
        assert g5.earlier_attempts() == []
        (earlier / "attempt-000001.json").write_text("{}")
        assert len(g5.earlier_attempts()) == 1
        monkeypatch.setattr(g5, "load_seal", lambda path=None: pytest.fail("the seal must not be read"))
        with pytest.raises(ValueError, match="earlier 3CAD design"):
            g5.confirm(output=tmp_path / "confirmation", authorize=True)
        assert not (tmp_path / "confirmation").exists()


def test_the_3cad_holdout_was_read_once_by_g5_under_its_seal():
    """g1 to g4 never read the hold-out; g5's one confirmation reserved generation, then evaluation, under its seal."""
    assert g5.earlier_attempts() == []
    attempts = [json.loads(p.read_text()) for p in sorted((g1.ROOT / g5.REGISTRY).glob("attempt-*.json"))]
    assert [(a["index"], a["stage"], a["context"]) for a in attempts] == [
        (1, "generation", "first_sealed_evaluation"), (2, "evaluation", "first_sealed_evaluation")]
    seal_bytes = (g1.ROOT / "artifacts/cad3_g5_confirmation_seal.json").read_bytes().replace(b"\r\n", b"\n")
    seal = json.loads(seal_bytes)
    assert {a["seal_hash"] for a in attempts} == {hashlib.sha256(seal_bytes).hexdigest()}
    assert all(sorted(a["source_hashes"]) == sorted(seal["source_hashes"]) for a in attempts)
    assert len(seal["source_hashes"]) == 1050
    result = json.loads((g1.ROOT / "artifacts/cad3_g5_confirmation_result.json").read_text())
    assert result["seal_sha256"] == attempts[0]["seal_hash"] and result["attempt"]["index"] == 2
    assert not result["policy_refitted"] and not result["thresholds_retuned"]


def test_verify_refuses_a_changed_binding_or_another_plan(tmp_path):
    from activevision.artifacts import sha256_file
    bound = tmp_path / "costs.json"
    bound.write_text("{}")
    plan = {"schema": g5.PLAN_SCHEMA, "categories": list(g5.CATEGORIES), "provenance": g5._provenance(),
            "bindings": {"g4_costs": {"path": str(bound), "sha256": sha256_file(bound)},
                         "spec": {"path": str(bound), "sha256": "later notes are allowed"}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    bound.write_text('{"gate": 0}')
    with pytest.raises(ValueError, match="bound g4_costs changed"):
        g5.verify(tmp_path / "plan.json")
    (tmp_path / "other.json").write_text(json.dumps({**plan, "schema": g4.PLAN_SCHEMA}))
    with pytest.raises(ValueError, match="not a g5 plan"):
        g5.verify(tmp_path / "other.json")
    (tmp_path / "moved.json").write_text(json.dumps({**plan, "bindings": {}, "provenance": {"x.py": "0"}}))
    with pytest.raises(ValueError, match="provenance"):
        g5.verify(tmp_path / "moved.json")


def test_policy_classes_pickle_under_the_package_module():
    assert g5.TablePolicy.__module__ == g5.Fixed.__module__ == "activevision.experiments.cad3_g5"
    source = (g1.ROOT / "src/activevision/experiments/cad3_g5.py").read_text()
    assert "from activevision.experiments import cad3_g5 as _package" in source.split('if __name__ == "__main__":')[1]


@pytest.mark.skipif(not (g1.ROOT / g4.SEAL).exists(), reason="g4 seal not present")
def test_g5_binds_g4_as_its_frozen_runner_left_it():
    from activevision.artifacts import sha256_file
    sealed = json.loads((g1.ROOT / g4.SEAL).read_text())
    assert g4._implementation() == sealed["implementation_sha256"]  # g1 to g4 unedited
    assert g4._provenance() == sealed["provenance"]
    assert set(g5._implementation()) == set(sealed["implementation_sha256"]) | {"g5"}
    assert g5._implementation()["g5"] == sha256_file(g1.ROOT / "src/activevision/experiments/cad3_g5.py")
    g5._check_g4()
    for split, path in g5.BOUND_LEDGERS.items():
        assert sha256_file(g1.ROOT / path) == sealed["files"][f"{split}_ledger"]["sha256"]
    assert sha256_file(g1.ROOT / g5.G4_POLICY / "recalibration.json") == sealed["files"]["recalibration"]["sha256"]
