"""g4 is g3's design on three hashed states per source; it reuses g3's frozen code and adds only a stopping screen."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate
from activevision.experiments import cad3_g4 as g4


def _shas(n, tag="s"):
    return [hashlib.sha256(f"{tag}{i}".encode()).hexdigest() for i in range(n)]


# --- population -------------------------------------------------------------------------

def test_severity_is_fixed_by_the_source_hash_and_balanced():
    shas = _shas(3000)
    for sha in shas[:20]:
        for axis in g4.FAULTS:
            digest = hashlib.sha256(f"g4:severity:{axis}:{sha}".encode()).hexdigest()
            assert g4.severity(axis, sha) == (3, 4, 5)[int(digest, 16) % 3]
    for axis in g4.FAULTS:
        drawn = np.array([g4.severity(axis, sha) for sha in shas])
        assert set(drawn) == {3, 4, 5}
        assert all(abs((drawn == v).mean() - 1 / 3) < .03 for v in (3, 4, 5))
    low, blur = (np.array([g4.severity(a, sha) for sha in shas]) for a in g4.FAULTS)
    assert .25 < (low == blur).mean() < .42  # the two faults are drawn separately
    assert g4.conditions(shas[0]) == (("clean", 0), ("lowlight", g4.severity("lowlight", shas[0])),
                                      ("blur", g4.severity("blur", shas[0])))
    for axis in ("clean", "noise"):
        with pytest.raises(ValueError, match="no drawn severity"):
            g4.severity(axis, shas[0])


def _ledger(split="development", per_category=6, seed=0, categories=g4.CATEGORIES):
    """g4 ledger rows; the axis is written into v2_p50 so a key model can read it back."""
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


def test_validate_ledger_requires_each_sources_three_drawn_states():
    w = _ledger(per_category=3)
    g4.validate_ledger(w, "development")
    with pytest.raises(ValueError, match="three states"):
        g4.validate_ledger(w.iloc[1:])
    fault = w.index[w.axis == "blur"][0]
    other = {3: 4, 4: 5, 5: 3}[int(w.loc[fault, "severity"])]
    moved = w.copy()
    moved.loc[fault, ["severity", "state_id"]] = [other, g1.state_id(w.loc[fault, "source_sha256"], "blur", other)]
    with pytest.raises(ValueError, match="three states"):
        g4.validate_ledger(moved)
    with pytest.raises(ValueError, match="duplicate"):
        g4.validate_ledger(pd.concat([w, w.iloc[:1]], ignore_index=True))
    with pytest.raises(ValueError, match="not all calibration"):
        g4.validate_ledger(w, "calibration")
    broken = w.copy()
    broken.loc[0, "v2_noise"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        g4.validate_ledger(broken)


def test_recalibration_is_g3s_on_g4_states(monkeypatch):
    w = _ledger("validation", per_category=9, seed=3)
    maps = g4.recalibration_maps(w, 1 / 3)
    monkeypatch.setattr(g3, "CONDITIONS", (("clean", 0), ("lowlight", 4), ("blur", 4)))  # g3 counts three per source
    assert maps == g3.recalibration_maps(w, 1 / 3)
    assert set(maps) == set(g4.CATEGORIES) and len(maps[g4.CATEGORIES[0]]) == len(g3.RESTORATIONS) * len(g3.SIZES)


@pytest.mark.skipif(not (g1.ROOT / g4.EXPLORATION_LEDGERS / "development_ledger.csv").exists(),
                    reason="exploration ledgers not present")
def test_the_exploration_ledgers_hold_exactly_g4s_states():
    for split in ("validation", "development"):
        w = pd.read_csv(g1.ROOT / g4.EXPLORATION_LEDGERS / f"{split}_ledger.csv")
        g4.validate_ledger(w, split)


# --- scoring ----------------------------------------------------------------------------

class _MeanRunner:
    def predict(self, batch):
        return SimpleNamespace(prob=batch.mean(dim=(1, 2, 3)).numpy())


class _Identity:
    def apply(self, raw):
        return raw


def test_score_is_g3s_frozen_scorer_under_each_sources_states(tmp_path, monkeypatch):
    import torch
    from PIL import Image

    class Invert(torch.nn.Module):
        def forward(self, x):
            return 1 - x

    rng = np.random.default_rng(2)
    sources = []
    for i, sha in enumerate(_shas(2, "score-")):
        Image.fromarray(rng.integers(0, 256, (600, 640, 3), dtype=np.uint8)).save(tmp_path / f"{i}.png")
        sources.append({"path": str(tmp_path / f"{i}.png"), "source_sha256": sha, "label": i})
    looks = {size: (_MeanRunner(), _Identity()) for size in g3.SIZES}
    restorers, net = g1.Restorers(), Invert().eval()
    table = g4.score(looks, net, restorers, sources, "Copper_Stator", "validation", "cpu")
    assert g3.CONDITIONS == g1.CONDITIONS  # restored after use
    assert list(table.columns) == g4.ledger_columns()
    assert list(table.state_id) == [i for s in sources for i in g4.state_ids(s["source_sha256"])]
    g4.validate_ledger(table, "validation")
    for s in sources:
        monkeypatch.setattr(g3, "CONDITIONS", g4.conditions(s["source_sha256"]))
        own = g3.score(looks, net, restorers, [s], "Copper_Stator", "validation", "cpu")
        mine = table[table.source_sha256 == s["source_sha256"]].reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, own)
    monkeypatch.undo()

    def fails(*args, **kwargs):
        raise RuntimeError("scorer failed")
    monkeypatch.setattr(g3, "score", fails)
    with pytest.raises(RuntimeError):
        g4.score(looks, net, restorers, sources, "Copper_Stator", "validation", "cpu")
    assert g3.CONDITIONS == g1.CONDITIONS


def test_exploration_match_reports_gaps_and_mismatched_states(tmp_path):
    _ledger(per_category=2).to_csv(tmp_path / "same.csv", index=False)
    w = pd.read_csv(tmp_path / "same.csv")  # the runner compares ledgers read back from CSV, as here
    same = g4.exploration_match(w, tmp_path / "same.csv")
    assert same["same_states"] and same["max_probability_gap"] == 0 and same["states_with_a_probability_gap"] == 0
    w.iloc[2:].to_csv(tmp_path / "fewer.csv", index=False)
    assert g4.exploration_match(w, tmp_path / "fewer.csv") == {"same_states": False}
    assert g4.exploration_match(w, tmp_path / "missing.csv") is None


# --- recogniser, prices ------------------------------------------------------------------

def test_recogniser_table_must_hold_the_seven_training_states(tmp_path):
    rows = [{"axis": a, "severity": v, **{s: 0. for s in gate.STATISTICS}} for a, v in g4.TABLE_CONDITIONS]
    pd.DataFrame(rows * 3).to_csv(tmp_path / "small.csv", index=False)
    with pytest.raises(ValueError, match="unexpected recogniser table"):
        g4.recogniser(tmp_path / "small.csv")
    assert g4.TABLE_CONDITIONS == (("clean", 0), ("lowlight", 3), ("lowlight", 4), ("lowlight", 5),
                                   ("blur", 3), ("blur", 4), ("blur", 5))


def test_prices_bind_g3s_frozen_prices_and_take_only_the_gate_from_g4(tmp_path, monkeypatch):
    R128 = {"classical:clahe": .06, "classical:unsharp": .05, "classical:bilateral": .08, "classical:default": .19}
    R512 = {"classical:clahe": .35, "classical:unsharp": 1.6, "classical:bilateral": 1.11, "classical:default": 2.51}
    for name in ("g1", "g2", "g3", "g4"):
        (tmp_path / name).mkdir()
    (tmp_path / "g1" / "costs.json").write_text(json.dumps({"restoration": {
        **{f"{r}@{g1.LOOK}": p for r, p in R128.items()}, **{f"{r}@{g1.REINSPECT}": 9. for r in R128}}}))
    (tmp_path / "g2" / "costs.json").write_text(json.dumps({"second_pass": 1.088}))
    (tmp_path / "g3" / "costs.json").write_text(json.dumps({"gate": .102, g3.LEARNED: .562, "classical_512": R512}))
    (tmp_path / "g4" / "costs.json").write_text(json.dumps({"gate": .071}))
    monkeypatch.setattr(g3, "G1", tmp_path / "g1")
    monkeypatch.setattr(g3, "G2", tmp_path / "g2")
    monkeypatch.setattr(g4, "G3", tmp_path / "g3")
    p = g4.prices(tmp_path / "g4")
    assert p["gate"] == .071 and p["second_pass"] == 1.088
    assert p["restoration"][f"{g3.LEARNED}@{g3.LOOK}"] == p["restoration"][f"{g3.LEARNED}@{g3.SECOND}"] == .562
    assert p["restoration"][f"classical:unsharp@{g3.SECOND}"] == 1.6
    assert p["restoration"][f"classical:unsharp@{g3.LOOK}"] == .05


# --- the screen and the verdict -----------------------------------------------------------

def _gate_inputs():
    from activevision.decision.protocol import load_voi_protocol
    rules = load_voi_protocol(g1.ROOT / g1.PROTOCOL).go_no_go
    metrics = {"mean_stop_correct": .7, "gain_over_stop": .03, "cascade_gain_over_stop": .01, "harmful_action_rate": .03,
               "restoration_harm_reduction": .4, "restoration_rate": .5, "min_restorations_per_category": 100,
               "sequential_oracle_gain": .1, "sources": 840, "restoration_useful": True}
    folds, risk = {c: .02 for c in g4.CATEGORIES}, {"supported": True, "evaluation_selective_risk": .08,
                                                     "evaluation_coverage": .7}
    return metrics, folds, risk, rules


def test_screen_applies_the_frozen_v5_research_checks_and_ignores_deployment():
    metrics, folds, risk, rules = _gate_inputs()
    passed = g4.screen_decision(metrics, folds, risk, rules, 250)
    assert passed["status"] == g4.SCREEN_PASS and not passed["failed"]
    assert {c["name"] for c in passed["checks"]} >= {"gain_over_stop", "gain_over_cascade", "harmful_action_rate",
                                                     "confirmation_sources", "restoration_harm_reduction"}
    assert not {c["name"] for c in passed["checks"]} & {"test_selective_risk", "test_coverage"}
    assert g4.screen_decision(metrics, folds, {**risk, "evaluation_selective_risk": .2}, rules, 250)["status"] \
        == g4.SCREEN_PASS
    one_fold = g4.screen_decision(metrics, {**folds, g4.CATEGORIES[6]: .009}, risk, rules, 250)
    assert one_fold["status"] == g4.SCREEN_NO_GO and one_fold["failed"]
    cascade = g4.screen_decision({**metrics, "cascade_gain_over_stop": .027}, folds, risk, rules, 250)
    assert cascade["status"] == g4.SCREEN_NO_GO and "gain_over_cascade" in cascade["failed"]
    useless = g4.screen_decision({**metrics, "restoration_useful": False}, folds, risk, rules, 250)
    assert useless["failed"] == ["restoration_useful"]


def test_verdict_uses_the_frozen_v5_gate_and_names_g4():
    metrics, folds, risk, rules = _gate_inputs()
    assert g4.verdict({**metrics, "sources": 1050}, folds, risk, rules, 250)["status"] \
        == "CAD3_G4_RESEARCH_AND_DEPLOYMENT_GO"
    blocked = g4.verdict({**metrics, "sources": 1050}, folds, {**risk, "evaluation_selective_risk": .11}, rules, 250)
    assert blocked["status"] == "CAD3_G4_RESEARCH_GO_DEPLOYMENT_BLOCKED"


# --- stage guards -------------------------------------------------------------------------

def test_stages_run_once_and_in_order(tmp_path, monkeypatch):
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(FileExistsError):
        g4.write_plan(tmp_path)
    with pytest.raises(ValueError, match="measure costs first"):
        g4.run(tmp_path / "plan.json")
    (tmp_path / "costs.json").write_text("{}")
    with pytest.raises(FileExistsError):
        g4.costs(tmp_path / "plan.json")
    policy = tmp_path / "policy"
    policy.mkdir()
    with pytest.raises(FileExistsError):
        g4.fit(tmp_path / "plan.json", policy)
    (policy / "review.json").write_text(json.dumps({"status": "CALIBRATION_NO_GO"}))
    with pytest.raises(ValueError, match="calibration did not pass"):
        g4.screen(tmp_path / "plan.json", policy)
    with pytest.raises(ValueError, match="calibration did not pass"):
        g4.seal(tmp_path / "plan.json", policy, tmp_path / "seal.json")
    (policy / "review.json").write_text(json.dumps({"status": "CALIBRATION_PASS"}))
    with pytest.raises(ValueError, match="screen did not pass"):
        g4.seal(tmp_path / "plan.json", policy, tmp_path / "seal.json")
    (policy / "screen.json").write_text(json.dumps({"status": g4.SCREEN_NO_GO}))
    with pytest.raises(ValueError, match="screen did not pass"):
        g4.seal(tmp_path / "plan.json", policy, tmp_path / "seal.json")
    with pytest.raises(FileExistsError, match="screen runs once"):
        g4.screen(tmp_path / "plan.json", policy)
    assert not (tmp_path / "seal.json").exists()
    with pytest.raises(ValueError, match="authorize-confirmation"):
        g4.confirm(authorize=False)


def test_confirm_refuses_when_an_earlier_design_recorded_an_attempt(tmp_path, monkeypatch):
    earlier = tmp_path / "cad3_attempts_g3"
    earlier.mkdir()
    monkeypatch.setattr(g4, "EARLIER_REGISTRIES", (tmp_path / "none", earlier))
    assert g4.earlier_attempts() == []
    (earlier / "attempt-000001.json").write_text("{}")
    assert len(g4.earlier_attempts()) == 1
    monkeypatch.setattr(g4, "load_seal", lambda path=None: pytest.fail("the seal must not be read"))
    with pytest.raises(ValueError, match="earlier 3CAD design"):
        g4.confirm(output=tmp_path / "confirmation", authorize=True)
    assert not (tmp_path / "confirmation").exists()


def test_no_earlier_3cad_design_has_read_the_holdout():
    assert g4.earlier_attempts() == []


def test_verify_refuses_a_changed_binding(tmp_path):
    from activevision.artifacts import sha256_file
    costs = tmp_path / "costs.json"
    costs.write_text("{}")
    plan = {"schema": g4.PLAN_SCHEMA, "categories": list(g4.CATEGORIES), "provenance": g4._provenance(),
            "bindings": {"g3_costs": {"path": str(costs), "sha256": sha256_file(costs)},
                         "spec": {"path": str(costs), "sha256": "later notes are allowed"}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    costs.write_text('{"gate": 0}')
    with pytest.raises(ValueError, match="bound g3_costs changed"):
        g4.verify(tmp_path / "plan.json")
    (tmp_path / "other.json").write_text(json.dumps({**plan, "schema": g3.PLAN_SCHEMA}))
    with pytest.raises(ValueError, match="not a g4 plan"):
        g4.verify(tmp_path / "other.json")


def test_g4_imports_g3_and_leaves_its_sealed_modules_alone():
    from activevision.artifacts import sha256_file
    seal = g1.ROOT / g3.SEAL
    if not seal.exists():
        pytest.skip("g3 seal not present")
    sealed = json.loads(seal.read_text())["implementation_sha256"]
    assert g3._implementation() == sealed
    assert set(g4._implementation()) == set(sealed) | {"g4"}
    assert g4._implementation()["g4"] == sha256_file(g1.ROOT / "src/activevision/experiments/cad3_g4.py")
