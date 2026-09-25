from argparse import Namespace
from types import SimpleNamespace
import json

import pytest

from activevision.experiments.visa_experiment import partition, safe_member, run, collect_calibration


def rows():
    return [{"source_sha256": f"{label}-{i}", "label": label, "category": "fixture", "path": f"{label}/{i}"}
            for label in (0, 1) for i in range(150)]


def test_visa_sources_reserved_deterministically_and_disjoint():
    data = rows()
    excluded = {"0-0", "1-0"}
    first = partition(data + [data[1]], excluded)
    assert first == partition(list(reversed(data)), excluded)
    assert len(first["development"]) == 45
    assert len(first["calibration"]) == 90
    seen = set(excluded)
    for split in first.values():
        hashes = {r["source_sha256"] for r in split}
        assert not seen & hashes
        assert len(hashes) == len(split)
        assert {r["label"] for r in split} == {0, 1}
        seen.update(hashes)


def test_duplicates_cannot_fill_quotas_or_conflict_labels():
    with pytest.raises(ValueError, match="insufficient"):
        partition(rows()[:10] * 100, set())
    data = rows()
    with pytest.raises(ValueError, match="conflicting"):
        partition(data + [{**data[0], "label": 1}], set())


@pytest.mark.parametrize("name", ["../x", "/tmp/x", "C:/x", "a\\x"])
def test_paths_are_confined(name):
    with pytest.raises(ValueError, match="unsafe"):
        safe_member(name)


def test_training_and_fresh_calibration_require_separate_authorization():
    with pytest.raises(ValueError, match="authorize-training"):
        run(Namespace(authorize_training=False))
    with pytest.raises(ValueError, match="authorize-calibration"):
        collect_calibration(Namespace(authorize_calibration=False))


def test_collection_locks_policy_before_any_outcomes_and_rejects_replacement(tmp_path, monkeypatch):
    import joblib
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.ranking import RankedVOIEstimator, RankerConfig
    from activevision.decision.splits import sample_id
    from activevision.experiments import visa_experiment, expand_calibration
    plan_path = tmp_path / "plan.json"
    plan_path.write_text("{}")
    model_path = tmp_path / "frozen.joblib"
    model_path.write_bytes(b"fixture model v1")
    checkpoint = tmp_path / "baseline_fixture_s0.pt"
    checkpoint.write_bytes(b"fixture classifier")
    atomic_write_json(checkpoint.with_suffix(".json"), {
        "checkpoint_sha256": sha256_file(checkpoint), "plan_sha256": sha256_file(plan_path)})
    plan = {"categories": {"fixture": {"development": [{"path": "dev-source"}]}}}
    monkeypatch.setattr(visa_experiment, "verify_plan", lambda path: plan)
    estimator = RankedVOIEstimator(RankerConfig(3, 1))
    estimator.utility_model = object()
    estimator.harm_bound = SimpleNamespace(training_groups=frozenset({sample_id("fixture", "dev-source")}), correction=None)
    monkeypatch.setattr(joblib, "load", lambda path: estimator)
    calls = []

    def execute(args, **kwargs):
        lock = json.loads((tmp_path / "calibration_lock.json").read_text())
        assert lock["model_sha256"] == sha256_file(model_path)
        assert kwargs["outcome_splits"] == ["calibration"]
        calls.append(True)

    monkeypatch.setattr(expand_calibration, "_run", execute)
    args = Namespace(plan=plan_path, frozen_model=model_path, authorize_calibration=True)
    collect_calibration(args)
    assert calls == [True]
    model_path.write_bytes(b"fixture changed model")
    with pytest.raises(ValueError, match="another policy"):
        collect_calibration(args)
    assert calls == [True]
