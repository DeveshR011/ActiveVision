import json

import pytest

from activevision.artifacts import atomic_write_json
from activevision.experiments import visa_resplit as resplit


def _rows(split, label, count):
    return [{"source_sha256": f"{split}-{label}-{i}", "label": label, "category": "fixture", "path": f"{split}/{label}/{i}"}
            for i in range(count)]


def _splits(normal=400, anomalous=40):
    # Mirrors VisA: 95 usable anomalies per category.
    return {"train": _rows("train", 0, normal) + _rows("train", 1, anomalous),
            "val": _rows("val", 0, normal // 4) + _rows("val", 1, 10),
            "development": _rows("development", 0, 30) + _rows("development", 1, 15),
            "calibration": _rows("calibration", 0, 60) + _rows("calibration", 1, 30)}


def _hashes(rows):
    return {r["source_sha256"] for r in rows}


def test_fresh_population_matches_development_prevalence_and_counts():
    result = resplit.resplit_category(_splits())
    fresh = result["calibration"]
    assert sum(r["label"] == 0 for r in fresh) == 84 and sum(r["label"] == 1 for r in fresh) == 42
    assert sum(r["label"] == 1 for r in result["train"]) == 31 and sum(r["label"] == 1 for r in result["val"]) == 7
    assert 12 * len(fresh) == 1512


def test_every_parent_source_is_used_once_and_exposed_only_trains():
    parent = _splits()
    result = resplit.resplit_category(parent)
    exposed = _hashes(parent["calibration"])
    assert exposed <= _hashes(result["train"])
    assert not exposed & (_hashes(result["val"]) | _hashes(result["development"]) | _hashes(result["calibration"]))
    assert result["development"] == parent["development"]
    everything = [r["source_sha256"] for split in result.values() for r in split]
    assert len(everything) == len(set(everything))
    assert set(everything) == {r["source_sha256"] for split in parent.values() for r in split}


def test_fresh_sources_come_only_from_sources_without_earlier_outcomes():
    parent = _splits()
    fresh = _hashes(resplit.resplit_category(parent)["calibration"])
    assert fresh <= _hashes(parent["train"]) | _hashes(parent["val"])


def test_resplit_is_deterministic_regardless_of_input_order():
    parent = _splits()
    shuffled = {name: list(reversed(rows)) for name, rows in parent.items()}
    assert _hashes(resplit.resplit_category(parent)["calibration"]) == _hashes(resplit.resplit_category(shuffled)["calibration"])


@pytest.mark.parametrize("splits", [_splits(normal=60), _splits(anomalous=30)])
def test_short_category_fails_instead_of_shrinking_the_population(splits):
    with pytest.raises(ValueError, match="insufficient"):
        resplit.resplit_category(splits)


@pytest.fixture
def parent_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(resplit, "verify_plan", lambda path: json.loads(path.read_text()))
    path = tmp_path / "parent" / "plan.json"
    path.parent.mkdir()
    atomic_write_json(path, {"experiment": "visa_supervised_v1", "schema_version": 1, "input_hashes": {},
                             "categories": {"fixture": _splits()}})
    return path


def test_prepare_refuses_existing_output_and_binds_parent(tmp_path, parent_plan):
    output = tmp_path / "v2"
    assert resplit.prepare(parent_plan, output)["calibration"] == 126
    plan = resplit.verify_resplit(output / "plan.json")
    assert plan["experiment"] == "visa_supervised_v1" and plan["experiment_variant"] == resplit.VARIANT
    assert plan["resplit"]["exposed_v1_calibration_use"] == "classifier_training_only_never_evidence"
    assert str(parent_plan.resolve()) in plan["input_hashes"]
    with pytest.raises(FileExistsError):
        resplit.prepare(parent_plan, output)


def test_prepare_refuses_a_resplit_as_parent(tmp_path, parent_plan):
    resplit.prepare(parent_plan, tmp_path / "v2")
    with pytest.raises(ValueError, match="original v1"):
        resplit.prepare(tmp_path / "v2" / "plan.json", tmp_path / "v3")


def _edit(path, change):
    plan = json.loads(path.read_text())
    change(plan)
    atomic_write_json(path, plan)


def test_verify_rejects_a_plan_with_an_exposed_source_as_evidence(tmp_path, parent_plan):
    resplit.prepare(parent_plan, tmp_path / "v2")
    path = tmp_path / "v2" / "plan.json"
    def swap(plan):
        splits = plan["categories"]["fixture"]
        exposed = next(r for r in splits["train"] if r["source_sha256"].startswith("calibration-"))
        splits["calibration"][0] = exposed
    _edit(path, swap)
    with pytest.raises(ValueError, match="deterministic re-split"):
        resplit.verify_resplit(path)


def test_verify_rejects_changed_parent_and_non_resplit_plans(tmp_path, parent_plan):
    with pytest.raises(ValueError, match="not a VisA re-split"):
        resplit.verify_resplit(parent_plan)
    resplit.prepare(parent_plan, tmp_path / "v2")
    _edit(parent_plan, lambda plan: plan.update(changed=True))
    with pytest.raises(ValueError, match="parent plan changed"):
        resplit.verify_resplit(tmp_path / "v2" / "plan.json")


def test_verify_rejects_tampered_exposure_record(tmp_path, parent_plan):
    resplit.prepare(parent_plan, tmp_path / "v2")
    path = tmp_path / "v2" / "plan.json"
    _edit(path, lambda plan: plan["resplit"]["exposed_v1_calibration_hashes"].pop())
    with pytest.raises(ValueError, match="exposed calibration record"):
        resplit.verify_resplit(path)


def test_run_requires_authorization_and_verifies_before_training(tmp_path, parent_plan, monkeypatch):
    resplit.prepare(parent_plan, tmp_path / "v2")
    path = tmp_path / "v2" / "plan.json"
    calls = []
    monkeypatch.setattr(resplit.visa_experiment, "run", lambda args: calls.append(args))
    with pytest.raises(ValueError, match="authorize-training"):
        resplit.run(path, False)
    _edit(path, lambda plan: plan["categories"]["fixture"]["calibration"].pop())
    with pytest.raises(ValueError):
        resplit.run(path, True)
    assert calls == []
