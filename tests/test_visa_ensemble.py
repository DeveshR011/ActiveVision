"""v3 ensemble plan, combination rule and its share of the re-split's fresh population."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.calibration import Calibration, fit_calibration
from activevision.experiments import visa_ensemble as ensemble
from activevision.experiments import visa_resplit
from activevision.experiments import voi_joint_v2 as v2
from activevision.experiments import voi_joint_v2_certify as certify
from activevision.rl.inference import ViewPrediction


def _categories():
    return {"c": {name: [{"source_sha256": f"{name}-{i}", "label": i % 2, "path": f"{name}/{i}", "category": "c"}
                         for i in range(4)] for name in ("train", "val", "development", "calibration")}}


@pytest.fixture
def parent_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(visa_resplit, "verify_resplit", lambda path: json.loads(path.read_text()))
    monkeypatch.setattr(ensemble, "verify_plan", lambda path: json.loads(path.read_text()))
    path = tmp_path / "resplit" / "plan.json"
    path.parent.mkdir()
    atomic_write_json(path, {"experiment": "visa_supervised_v1", "experiment_variant": visa_resplit.VARIANT,
                             "input_hashes": {}, "categories": _categories()})
    return path


def _edit(path, change):
    plan = json.loads(path.read_text())
    change(plan)
    atomic_write_json(path, plan)


def test_prepare_keeps_the_resplit_populations_and_binds_the_parent(tmp_path, parent_plan):
    ensemble.prepare(parent_plan, tmp_path / "v3")
    plan = ensemble.verify_ensemble(tmp_path / "v3" / "plan.json")
    assert plan["categories"] == json.loads(parent_plan.read_text())["categories"]
    assert plan["ensemble"]["seeds"] == [0, 1, 2] and plan["ensemble"]["parent_plan_sha256"] == sha256_file(parent_plan)
    assert ensemble.population_root(plan) == parent_plan.parent.resolve()
    with pytest.raises(FileExistsError):
        ensemble.prepare(parent_plan, tmp_path / "v3")


@pytest.mark.parametrize("change, message", [
    (lambda plan: plan["ensemble"].update(seeds=[0, 1]), "not a VisA ensemble plan"),
    (lambda plan: plan.update(experiment_variant=visa_resplit.VARIANT), "not a VisA ensemble plan"),
    (lambda plan: plan["categories"]["c"]["calibration"].pop(), "re-split populations"),
])
def test_verify_rejects_a_changed_ensemble_plan(tmp_path, parent_plan, change, message):
    ensemble.prepare(parent_plan, tmp_path / "v3")
    _edit(tmp_path / "v3" / "plan.json", change)
    with pytest.raises(ValueError, match=message):
        ensemble.verify_ensemble(tmp_path / "v3" / "plan.json")


def test_verify_rejects_a_changed_parent(tmp_path, parent_plan):
    ensemble.prepare(parent_plan, tmp_path / "v3")
    _edit(parent_plan, lambda plan: plan.update(changed=True))
    with pytest.raises(ValueError, match="parent plan changed"):
        ensemble.verify_ensemble(tmp_path / "v3" / "plan.json")


def test_rule_is_fitted_on_the_mean_of_member_calibrated_probabilities():
    labels = np.array([0, 0, 1, 1, 0, 1])
    probs = [np.array([.1, .4, .6, .9, .3, .7]), np.array([.2, .3, .8, .7, .5, .6])]
    calibrations = [Calibration(temperature=2.), Calibration(temperature=.5)]
    combined = np.mean([c.apply(p) for p, c in zip(probs, calibrations)], 0)
    assert ensemble.fit_ensemble_rule(labels, probs, calibrations) == fit_calibration(labels, combined)


class Member:
    embedding_dim = 2

    def __init__(self, probs, calibration):
        self.probs, self.calibration = probs, calibration

    def predict_views(self, views, resolutions):
        return [ViewPrediction(prob=p, confidence=max(p, 1 - p), embedding=np.array([p, 1.], dtype=np.float32),
                               calibration=self.calibration) for p in self.probs[:len(views)]]


def test_predictor_averages_calibrated_members_in_order_under_the_shared_rule():
    rule = Calibration(temperature=1., threshold=.4)
    sharp = Calibration(temperature=.5)
    predictor = ensemble.EnsemblePredictor([Member([.2, .9], Calibration()), Member([.6, .7], sharp)], rule)
    first, second = predictor.predict_views([np.zeros((4, 4, 3))] * 2, [64, 64])
    assert first.prob == pytest.approx((.2 + sharp.apply(np.array([.6]))[0]) / 2)
    assert second.prob > first.prob and first.calibration is rule and second.confidence == max(second.prob, 1 - second.prob)
    assert first.embedding.tolist() == pytest.approx([.4, 1.]) and predictor.embedding_dim == 2
    assert predictor.predict_view(np.zeros((4, 4, 3)), 64).prob == pytest.approx(first.prob)


def test_predictor_needs_members():
    with pytest.raises(ValueError):
        ensemble.EnsemblePredictor([], Calibration())


def _member(directory, category, seed, plan_hash, receipt_seed=None, **receipt):
    checkpoint = ensemble.member_path(directory, category, seed)
    checkpoint.write_bytes(f"weights-{seed}".encode())
    atomic_write_json(checkpoint.with_suffix(".json"), {"plan_sha256": plan_hash,
        "seed": seed if receipt_seed is None else receipt_seed, "checkpoint_sha256": sha256_file(checkpoint), **receipt})


def test_member_hashes_require_every_seed_bound_to_this_plan(tmp_path):
    for seed in ensemble.SEEDS:
        _member(tmp_path, "c", seed, "plan")
    assert set(ensemble.category_member_hashes(tmp_path, "c", "plan")) == {"0", "1", "2"}
    with pytest.raises(ValueError, match="not bound"):
        ensemble.category_member_hashes(tmp_path, "c", "other plan")
    _member(tmp_path, "c", 2, "plan", receipt_seed=1)
    with pytest.raises(ValueError, match="not bound"):
        ensemble.category_member_hashes(tmp_path, "c", "plan")
    ensemble.member_path(tmp_path, "c", 1).unlink()
    with pytest.raises(ValueError, match="missing"):
        ensemble.category_member_hashes(tmp_path, "c", "plan")


def test_seed_zero_is_copied_unchanged_only_from_a_bound_parent(tmp_path, parent_plan):
    ensemble.prepare(parent_plan, tmp_path / "v3")
    plan_path = tmp_path / "v3" / "plan.json"
    plan = json.loads(plan_path.read_text())
    _member(parent_plan.parent, "c", 0, sha256_file(parent_plan), training_history={"val_auroc": [.9]})
    ensemble._reuse_seed_zero(plan_path.parent, plan, "c", sha256_file(plan_path))
    copied = ensemble.member_path(plan_path.parent, "c", 0)
    assert copied.read_bytes() == ensemble.member_path(parent_plan.parent, "c", 0).read_bytes()
    receipt = json.loads(copied.with_suffix(".json").read_text())
    assert receipt["plan_sha256"] == sha256_file(plan_path) and receipt["training_history"] == {"val_auroc": [.9]}
    _member(parent_plan.parent, "c", 0, "another plan")
    with pytest.raises(ValueError, match="parent plan"):
        ensemble._reuse_seed_zero(plan_path.parent, plan, "c", sha256_file(plan_path))


def test_fresh_collection_never_trains_a_missing_member(tmp_path):
    with pytest.raises(ValueError, match="never trains"):
        ensemble._ensure_members(tmp_path, {}, "c", "plan", None, allow_training=False)


def test_training_requires_authorization(tmp_path):
    with pytest.raises(ValueError, match="authorize-training"):
        ensemble.run(tmp_path / "plan.json", False)


@pytest.fixture
def fresh_plan(tmp_path, parent_plan, monkeypatch):
    ensemble.prepare(parent_plan, tmp_path / "v3")
    plan_path = tmp_path / "v3" / "plan.json"
    for seed in ensemble.SEEDS:
        _member(plan_path.parent, "c", seed, sha256_file(plan_path))
    generated = []
    monkeypatch.setattr(ensemble, "_generate", lambda *args, **kwargs: generated.append(kwargs))
    return SimpleNamespace(path=plan_path, generated=generated)


def test_collect_fresh_refuses_a_policy_not_fitted_on_exactly_development(fresh_plan, tmp_path):
    import joblib
    model = tmp_path / "model.joblib"
    joblib.dump({"not": "a policy"}, model)
    with pytest.raises(ValueError, match="uncalibrated policy"):
        ensemble.collect_fresh(fresh_plan.path, model)
    assert fresh_plan.generated == [] and not (fresh_plan.path.parent / "calibration_lock.json").exists()


# --- shared fresh population under the certify lifecycle ------------------------


FRESH = 1512


class StubPolicy:
    harm_bound = SimpleNamespace(training_groups=frozenset({"development-0"}))

    @staticmethod
    def select(rows):
        return rows[rows.action_kind != "STOP"].reset_index(drop=True)


@pytest.fixture
def shared(tmp_path, monkeypatch):
    root = tmp_path / "resplit"
    root.mkdir()
    fresh_rows = [{"source_sha256": str(i)} for i in range(FRESH)]
    root_plan = root / "plan.json"
    atomic_write_json(root_plan, {"experiment_variant": visa_resplit.VARIANT, "categories": {"c": {"calibration": fresh_rows}}})
    v3 = tmp_path / "v3"
    v3.mkdir()
    plan_path = v3 / "plan.json"
    plan = {"experiment_variant": ensemble.VARIANT, "categories": {"c": {"calibration": fresh_rows}},
            "ensemble": {"parent_plan": str(root_plan)}}
    atomic_write_json(plan_path, plan)
    (v3 / "baseline_c_s0.pt").write_bytes(b"seed0")
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    for name in certify.BUNDLE_FILES:
        (frozen / name).write_text(name)
    design = v2.load_design()
    contract = {"plan_path": str(plan_path), "plan_sha256": sha256_file(plan_path), "design": design,
        "certificate": design["certificate"], "n_plan": design["n_plan"], "implementation_hashes": {"v2": "x"}}
    audit = {"model_sha256": sha256_file(frozen / "model.joblib"), "contract_sha256": "c", "selection_sha256": "s"}
    members = {"c": {"0": "a", "1": "b", "2": "c"}}
    state = SimpleNamespace(root=root, v3=v3, frozen=frozen, collected=[], members=members, audit=audit)
    monkeypatch.setattr(certify.v2, "load_frozen", lambda directory: (StubPolicy(), contract, audit))
    monkeypatch.setattr(certify, "run_heartbeat", lambda directory: nullcontext())
    monkeypatch.setattr(ensemble, "verify_ensemble", lambda path: json.loads(path.read_text()))
    monkeypatch.setattr(ensemble, "member_hashes", lambda directory, plan: state.members)

    def collect_fresh(path, model):
        # The shared population must be reserved before any fresh outcome exists.
        assert (root / certify.RESERVATION).exists() and (v3 / certify.LOCK).exists()
        state.collected.append(model)
        atomic_write_json(v3 / "calibration_lock.json", {"model_sha256": audit["model_sha256"],
            "plan_sha256": contract["plan_sha256"], "checkpoints": {"c": sha256_file(v3 / "baseline_c_s0.pt")},
            "ensemble_checkpoints": members})

    monkeypatch.setattr(ensemble, "collect_fresh", collect_fresh)
    rows = pd.DataFrame([{"sample_id": f"fresh-{i}", "action_kind": kind, "action_key": kind.lower(),
        "hardware_profile": "resident", "expected_utility": u, "harmful_probability": 0.}
        for i in range(FRESH) for kind, u in (("STOP", 0.), ("CROP", .05))])
    ledger = v3 / "calibration_ledger.csv"
    ledger.write_text("ledger")
    monkeypatch.setattr(certify, "verified_ledger", lambda path, split: (plan, rows, ledger))
    return state


def test_ensemble_collection_reserves_the_resplit_population_first(shared):
    certify.collect(shared.frozen)
    reservation = json.loads((shared.root / certify.RESERVATION).read_text())
    assert reservation["plan_variant"] == ensemble.VARIANT and reservation["model_sha256"] == shared.audit["model_sha256"]
    assert shared.collected == [shared.frozen / "model.joblib"]
    certify.collect(shared.frozen)
    assert len(shared.collected) == 2


def test_resplit_collection_is_refused_once_the_ensemble_reserved_the_population(shared):
    certify.collect(shared.frozen)
    assert certify._exposed(shared.root)


@pytest.mark.parametrize("exposure", ["calibration_lock.json", "outcomes_calibration_c_sev0.csv", certify.LOCK])
def test_ensemble_collection_is_refused_when_the_resplit_already_used_the_population(shared, exposure):
    (shared.root / exposure).write_text("{}")
    with pytest.raises(ValueError, match="already exposed"):
        certify.collect(shared.frozen)
    assert shared.collected == [] and not (shared.v3 / certify.LOCK).exists()


def test_ensemble_certification_passes_and_checks_every_member(shared, tmp_path):
    certify.collect(shared.frozen)
    assert certify.calibrate(shared.frozen, tmp_path / "certified")["status"] == "CALIBRATION_PASS"
    shared.members = {"c": {"0": "a", "1": "retrained", "2": "c"}}
    with pytest.raises(ValueError, match="classifier changed"):
        certify.calibrate(shared.frozen, tmp_path / "certified_again")


def test_ensemble_certification_refuses_a_changed_reservation(shared, tmp_path):
    certify.collect(shared.frozen)
    atomic_write_json(shared.root / certify.RESERVATION, {"purpose": "someone else"})
    with pytest.raises(ValueError, match="reserved by another plan"):
        certify.calibrate(shared.frozen, tmp_path / "certified")
    with pytest.raises(ValueError, match="reserved by another plan"):
        certify.collect(shared.frozen)
