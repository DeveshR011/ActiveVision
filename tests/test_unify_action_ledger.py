"""The ledger merge freezes source-level splits and binds them to its inputs."""

import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.experiments import unify_action_ledger as unify


SOURCES = range(12)
ACTION_FIELDS = {"split_seed": 0, "severity": 4, "resolution": 64, "preset_id": None, "view_left": 0, "view_top": 0,
    "view_width": 128, "view_height": 128, "view_fraction": 1.0, "label": 1, "before_prob": 0.2,
    "before_confidence": 0.8, "before_entropy": 0.5, "before_prediction": 0, "before_correct": 0, "after_prob": 0.2,
    "after_confidence": 0.8, "after_entropy": 0.5, "after_prediction": 0, "after_correct": 0, "prob_shift": 0.0,
    "embedding_l2": 0.0, "embedding_cosine_distance": 0.0, "outcome": "stable_wrong", "risk_reduction": 0,
    "incremental_cost": 0.0, "utility": 0.0, "protocol_hash": "action", "action_key": "stop", "action_kind": "STOP"}


def _actions():
    return pd.DataFrame([{**ACTION_FIELDS, "category": category, "sample_index": index,
                          "sample_path": f"{category}/{index}.png"} for category in ("a", "b") for index in SOURCES])


def _restorations():
    return pd.DataFrame([{"category": category, "split_seed": 0, "severity": 4, "index": index, "candidate_seed": 0,
        "label": 1, "original_prob": 0.2, "original_prediction": 0, "original_correct": 0, "restored_prob": 0.8,
        "restored_prediction": 1, "restored_correct": 1, "risk_reduction": 1, "outcome": "helpful",
        "embedding_l2": 1.0, "embedding_cosine_distance": 0.1} for category in ("a", "b") for index in SOURCES])


@pytest.fixture
def paths(tmp_path):
    result = SimpleNamespace(actions=tmp_path / "actions.csv", restorations=tmp_path / "restorations.csv",
        costs=tmp_path / "costs.json", output=tmp_path / "unified.csv", split=tmp_path / "split.csv",
        evaluation=tmp_path / "evaluation.csv")
    _actions().to_csv(result.actions, index=False)
    _restorations().to_csv(result.restorations, index=False)
    atomic_write_json(result.costs, {"tier3_pricings": {"resident": 10.0, "swapped": 20.0}})
    return result


def _main(paths):
    return unify.main(["--actions", str(paths.actions), "--restorations", str(paths.restorations),
        "--tier-costs", str(paths.costs), "--output", str(paths.output), "--split-output", str(paths.split),
        "--restoration-evaluation-output", str(paths.evaluation)])


def test_every_source_stays_in_one_split_across_all_evidence(paths):
    assert _main(paths) == 0
    table = pd.read_csv(paths.output)
    assert table.groupby("sample_id")["protocol_split"].nunique().max() == 1
    assert set(table["protocol_split"]) == {"development", "calibration", "test"}
    assert set(table["evidence_source"]) == {"inspection", "restoration"}
    assert set(table["hardware_profile"]) == {"resident", "swapped"}


def test_outputs_bind_the_exact_inputs_and_perform_no_training(paths):
    _main(paths)
    summary = json.loads(paths.output.with_suffix(".json").read_text())
    hashes = {"actions": sha256_file(paths.actions), "restorations": sha256_file(paths.restorations),
              "tier_costs": sha256_file(paths.costs), "protocol": sha256_file(unify.Path("configs/voi_protocol.yaml"))}
    expected = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()
    assert summary["status"] == "PRETRAINING_DATA_FROZEN" and summary["training_performed"] is False
    assert summary["input_hashes"] == hashes and summary["protocol_hash"] == expected
    for path in (paths.output, paths.split, paths.evaluation):
        assert set(pd.read_csv(path)["unified_protocol_hash"]) == {expected}
    frozen = json.loads(paths.split.with_suffix(".json").read_text())
    assert frozen["status"] == "LEAKAGE_SAFE_SPLITS_FROZEN" and frozen["manifest_sha256"] == sha256_file(paths.split)
    assert frozen["source_images"] == 24 and sum(frozen["split_counts"].values()) == 24


def test_changing_an_input_changes_the_hash_but_not_the_split(paths):
    _main(paths)
    first = pd.read_csv(paths.split)
    atomic_write_json(paths.costs, {"tier3_pricings": {"resident": 11.0, "swapped": 20.0}})
    _main(paths)
    second = pd.read_csv(paths.split)
    assert set(first["unified_protocol_hash"]) != set(second["unified_protocol_hash"])
    columns = ["category", "sample_id", "protocol_split"]
    pd.testing.assert_frame_equal(first[columns], second[columns])


def test_restoration_manifest_lists_each_resident_restored_source_once(paths):
    _main(paths)
    table = pd.read_csv(paths.output)
    manifest = pd.read_csv(paths.evaluation)
    restored = table[(table["action_kind"] == "RESTORE") & (table["hardware_profile"] == "resident")]
    assert len(manifest) == 24 and manifest["sample_id"].is_unique
    assert set(manifest["sample_id"]) == set(restored["sample_id"])
    summary = json.loads(paths.output.with_suffix(".json").read_text())
    assert summary["restoration_evaluation_sources"] == 24


def test_unreadable_input_writes_nothing(paths):
    paths.restorations.unlink()
    with pytest.raises(FileNotFoundError):
        _main(paths)
    assert not paths.output.exists() and not paths.split.exists() and not paths.evaluation.exists()
