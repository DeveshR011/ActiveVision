"""v2 fresh collection is one-shot and certification applies the frozen rule exactly once."""

from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.experiments import voi_joint_v2 as v2
from activevision.experiments import voi_joint_v2_certify as certify
from activevision.experiments.visa_resplit import VARIANT


FRESH = 1512


def _rows(harm=0.):
    return pd.DataFrame([{"sample_id": f"fresh-{i}", "action_kind": kind, "action_key": kind.lower(),
        "hardware_profile": "resident", "expected_utility": utility, "harmful_probability": h}
        for i in range(FRESH) for kind, utility, h in (("STOP", 0., 0.), ("CROP", .05, harm))])


class StubPolicy:
    harm_bound = SimpleNamespace(training_groups=frozenset({"development-0"}))

    @staticmethod
    def select(rows):
        return rows[rows.action_kind != "STOP"].reset_index(drop=True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    plan_path = experiment / "plan.json"
    plan = {"experiment_variant": VARIANT,
            "categories": {"c": {"calibration": [{"source_sha256": str(i)} for i in range(FRESH)]}}}
    atomic_write_json(plan_path, plan)
    checkpoint = experiment / "baseline_c_s0.pt"
    checkpoint.write_bytes(b"checkpoint")
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    for name in certify.BUNDLE_FILES:
        (frozen / name).write_text(name)
    design = v2.load_design()
    contract = {"plan_path": str(plan_path), "plan_sha256": sha256_file(plan_path), "design": design,
        "certificate": design["certificate"], "n_plan": design["n_plan"], "implementation_hashes": {"v2": "x"},
        "hardware_profiles": ["resident"]}
    audit = {"model_sha256": sha256_file(frozen / "model.joblib"), "contract_sha256": "c", "selection_sha256": "s"}
    state = SimpleNamespace(collected=[], rows=_rows(), contract=contract)
    monkeypatch.setattr(certify.v2, "load_frozen", lambda directory: (StubPolicy(), state.contract, audit))
    monkeypatch.setattr(certify, "verify_resplit", lambda path: json.loads(path.read_text()))
    monkeypatch.setattr(certify, "run_heartbeat", lambda directory: nullcontext())

    def collector(args):
        # The lifecycle lock must exist before any fresh outcome is computed.
        assert (experiment / certify.LOCK).exists()
        state.collected.append(args)
        atomic_write_json(experiment / "calibration_lock.json", {"model_sha256": audit["model_sha256"],
            "plan_sha256": contract["plan_sha256"], "checkpoints": {"c": sha256_file(checkpoint)}})

    monkeypatch.setattr(certify, "collect_calibration_locked", collector)
    ledger = experiment / "calibration_ledger.csv"
    ledger.write_text("ledger")
    monkeypatch.setattr(certify, "verified_ledger", lambda path, split: (plan, state.rows, ledger))
    state.__dict__.update(experiment=experiment, plan_path=plan_path, frozen=frozen, checkpoint=checkpoint, audit=audit)
    return state


def test_bundle_frozen_on_the_v1_plan_is_refused_before_anything_is_written(world):
    atomic_write_json(world.plan_path, {"experiment": "visa_supervised_v1", "categories": {}})
    world.contract["plan_sha256"] = sha256_file(world.plan_path)
    with pytest.raises(ValueError, match="re-split plan"):
        certify.collect(world.frozen)
    assert world.collected == [] and not (world.experiment / certify.LOCK).exists()


def test_collection_locks_the_policy_then_runs_the_collector_once(world):
    certify.collect(world.frozen)
    lock = json.loads((world.experiment / certify.LOCK).read_text())
    assert lock["model_sha256"] == world.audit["model_sha256"] and lock["n_plan"] == 1500
    assert lock["certifier_sha256"] == sha256_file(Path(certify.__file__))
    assert [args.frozen_model for args in world.collected] == [world.frozen / "model.joblib"]


def test_identical_policy_may_resume_but_another_policy_is_refused(world):
    certify.collect(world.frozen)
    certify.collect(world.frozen)
    assert len(world.collected) == 2
    world.audit["model_sha256"] = "another"
    with pytest.raises(ValueError, match="another policy"):
        certify.collect(world.frozen)
    assert len(world.collected) == 2


@pytest.mark.parametrize("exposure", ["calibration_lock.json", "joint_lifecycle_lock.json", "outcomes_calibration_c_sev0.csv"])
def test_population_exposed_by_another_lifecycle_is_refused(world, exposure):
    (world.experiment / exposure).write_text("{}")
    with pytest.raises(ValueError, match="already exposed"):
        certify.collect(world.frozen)
    assert world.collected == [] and not (world.experiment / certify.LOCK).exists()


def test_population_smaller_than_n_plan_is_refused_before_collection(world):
    world.contract["n_plan"] = FRESH + 1
    with pytest.raises(ValueError, match="N_plan"):
        certify.collect(world.frozen)
    assert world.collected == [] and not (world.experiment / certify.LOCK).exists()


def test_collect_requires_explicit_authorization(world):
    with pytest.raises(SystemExit):
        certify.main(["collect", "--frozen", str(world.frozen)])
    assert world.collected == []


def test_safe_policy_passes_with_a_byte_identical_bundle(world, tmp_path):
    certify.collect(world.frozen)
    output = tmp_path / "certified"
    verdict = certify.calibrate(world.frozen, output)
    assert verdict["status"] == "CALIBRATION_PASS" and verdict["certificate"]["source_count"] == FRESH
    assert verdict["policy_refitted"] is False and not verdict["deployment_authorized"] and not verdict["ppo_authorized"]
    assert all((output / name).read_bytes() == (world.frozen / name).read_bytes() for name in certify.BUNDLE_FILES)
    release = json.loads((output / "release.json").read_text())
    assert release["verdict_sha256"] == sha256_file(output / "verdict.json")


def test_harmful_policy_fails_certification(world, tmp_path):
    world.rows = _rows(harm=.2)
    certify.collect(world.frozen)
    verdict = certify.calibrate(world.frozen, tmp_path / "certified")
    assert verdict["status"] == "CALIBRATION_NO_GO" and verdict["certificate"]["excess_active_harm_upper_bound"] > 0


def test_policy_that_never_acts_cannot_pass(world, tmp_path, monkeypatch):
    monkeypatch.setattr(StubPolicy, "select", staticmethod(lambda rows: rows[rows.action_kind == "STOP"]))
    certify.collect(world.frozen)
    assert certify.calibrate(world.frozen, tmp_path / "certified")["status"] == "CALIBRATION_NO_GO"


def _break_collector_lock(world, key, value):
    path = world.experiment / "calibration_lock.json"
    lock = json.loads(path.read_text())
    lock[key] = value
    atomic_write_json(path, lock)


@pytest.mark.parametrize("tamper, message", [
    (lambda w: atomic_write_json(w.experiment / certify.LOCK, {"model_sha256": "other"}), "lifecycle lock"),
    (lambda w: _break_collector_lock(w, "model_sha256", "other"), "collector policy lock"),
    (lambda w: w.checkpoint.write_bytes(b"retrained"), "classifier changed"),
    (lambda w: setattr(w, "rows", w.rows.assign(sample_id=w.rows.sample_id.replace("fresh-0", "development-0"))),
     "overlaps model training"),
    (lambda w: setattr(w, "rows", w.rows[w.rows.sample_id != "fresh-0"]), "N_plan"),
])
def test_certification_refuses_any_broken_binding(world, tmp_path, tamper, message):
    world.contract["n_plan"] = FRESH  # Dropping one source must then fall below N_plan.
    certify.collect(world.frozen)
    tamper(world)
    with pytest.raises(ValueError, match=message):
        certify.calibrate(world.frozen, tmp_path / "certified")
    assert not (tmp_path / "certified").exists()


def test_certification_never_overwrites_an_existing_output(world, tmp_path):
    certify.collect(world.frozen)
    (tmp_path / "certified").mkdir()
    with pytest.raises(FileExistsError):
        certify.calibrate(world.frozen, tmp_path / "certified")


@pytest.fixture
def certified(world, tmp_path):
    certify.collect(world.frozen)
    bundle = tmp_path / "certified"
    certify.calibrate(world.frozen, bundle)
    return bundle


def test_certified_bundle_decides_one_state_and_falls_back_to_stop(certified):
    rows = _rows().drop(columns=["expected_utility", "harmful_probability"])
    decision = certify.CertifiedJointPolicyV2(certified).decide(rows[rows.sample_id == "fresh-0"].iloc[[1]])
    assert decision["action_kind"] == "CROP" and decision["deployment_authorized"] is False


def test_adapter_rejects_target_columns_and_tampered_evidence(certified):
    policy = certify.CertifiedJointPolicyV2(certified)
    with pytest.raises(ValueError, match="target-only"):
        policy.decide(_rows().head(2))
    candidates = _rows().drop(columns=["expected_utility", "harmful_probability"])
    with pytest.raises(ValueError, match="hardware profile"):
        policy.decide(candidates.head(2).assign(hardware_profile="swapped"))
    with pytest.raises(ValueError, match="exactly one state"):
        policy.decide(candidates.head(4))
    verdict = json.loads((certified / "verdict.json").read_text())
    verdict["status"] = "CALIBRATION_PASS" if verdict["status"] != "CALIBRATION_PASS" else "CALIBRATION_NO_GO"
    (certified / "verdict.json").write_text(json.dumps(verdict))
    with pytest.raises(ValueError, match="evidence mismatch"):
        certify.CertifiedJointPolicyV2(certified)


def test_adapter_blocks_a_failed_policy(world, tmp_path):
    world.rows = _rows(harm=.2)
    certify.collect(world.frozen)
    certify.calibrate(world.frozen, tmp_path / "certified")
    rows = _rows().drop(columns=["expected_utility", "harmful_probability"])
    with pytest.raises(ValueError, match="failed fresh calibration"):
        certify.CertifiedJointPolicyV2(tmp_path / "certified").decide(rows.head(2))


@pytest.mark.skipif(not Path("outputs/visa_joint_v2_1/audit.json").exists(), reason="local re-freeze absent")
def test_local_v2_freeze_on_the_exposed_v1_plan_cannot_collect():
    with pytest.raises(ValueError, match="re-split plan"):
        certify.binding(Path("outputs/visa_joint_v2_1"))
