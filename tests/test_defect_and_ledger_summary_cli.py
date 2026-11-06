"""Defect-area statistics and the label-aware action-ledger summary."""

import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from activevision.artifacts import sha256_file
from activevision.decision.ledger import build_initial_ledger_rows
from activevision.experiments import defect_stats, evaluate_action_ledger
from activevision.rl.env import EnvConfig
from activevision.rl.inference import ViewPrediction
from activevision.rl.reward import RewardConfig


def _mask(root, category, defect, name, on_pixels, side=10):
    (root / category / "test").mkdir(parents=True, exist_ok=True)
    directory = root / category / "ground_truth" / defect
    directory.mkdir(parents=True, exist_ok=True)
    array = np.zeros((side, side), dtype=np.uint8)
    array.flat[:on_pixels] = 255
    Image.fromarray(array).save(directory / f"{name}_mask.png")


def test_area_fraction_reads_only_masks_and_labels_each_defect_type(tmp_path):
    _mask(tmp_path, "pill", "crack", "000", 25)
    _mask(tmp_path, "pill", "scratch", "000", 50)
    (tmp_path / "pill" / "ground_truth" / "crack" / "notes.png").write_bytes(b"not a mask")
    assert defect_stats.defect_area_fractions(tmp_path, "pill") == [("crack", 0.25), ("scratch", 0.5)]


def test_category_without_ground_truth_has_no_fractions(tmp_path):
    assert defect_stats.defect_area_fractions(tmp_path, "missing") == []


def test_table_sorts_smallest_defect_first_and_skips_categories_without_masks(tmp_path):
    _mask(tmp_path, "big", "x", "000", 90)
    _mask(tmp_path, "small", "x", "000", 10)
    _mask(tmp_path, "small", "x", "001", 30)
    (tmp_path / "none" / "test").mkdir(parents=True)
    table = defect_stats.build_table(tmp_path)
    assert table["category"].tolist() == ["small", "big"]
    assert table.loc[0, "n_masks"] == 2 and table.loc[0, "median_area_fraction"] == pytest.approx(0.2)


def test_empty_dataset_gives_an_empty_table_with_the_same_columns(tmp_path):
    table = defect_stats.build_table(tmp_path)
    assert table.empty and "median_area_fraction" in table


@pytest.mark.parametrize("n, expected", [(2, ["a", "e"]), (3, ["a", "c", "e"]), (9, ["a", "b", "c", "d", "e"])])
def test_selection_spans_both_ends_of_the_spectrum(n, expected):
    assert defect_stats.select_spanning_categories(pd.DataFrame({"category": list("abcde")}), n) == expected


def test_selection_from_an_empty_table_is_empty():
    assert defect_stats.select_spanning_categories(pd.DataFrame(columns=["category"])) == []


def test_main_writes_the_table_and_fails_when_no_masks_exist(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    output = tmp_path / "out"
    argv = ["--dataset-root", str(root), "--output-dir", str(output)]
    assert defect_stats.main(argv) == 1
    assert not output.exists()
    _mask(root, "pill", "crack", "000", 25)
    assert defect_stats.main(argv) == 0
    assert pd.read_csv(output / "defect_area_by_category.csv")["category"].tolist() == ["pill"]


class ResolutionPredictor:
    embedding_dim = 2

    def predict_view(self, view, resolution):
        probability = 0.8 if resolution >= 64 else 0.2
        return ViewPrediction(prob=probability, confidence=0.8, embedding=np.array([probability, 0.0], dtype=np.float32))


def _ledger(path):
    config = EnvConfig(base_resolution=64, resolution_levels=(32, 64), zoom_levels=(0.5,), min_crop_size=8,
                       reward=RewardConfig(cost_weight=0.1))
    rows = []
    # A label-0 state makes the costliest action wrong, so utility and cost disagree.
    for index, label in enumerate((1, 1, 1, 0)):
        rows.extend(build_initial_ledger_rows(np.zeros((64, 64, 3), dtype=np.uint8), label, ResolutionPredictor(), config,
            metadata={"category": "a", "split_seed": 0, "severity": 0, "sample_index": index, "sample_path": f"{index}.png",
                      "protocol_hash": "fixture"}))
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def summary_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_action_ledger, "experiment_provenance", lambda *args, **kwargs: {"fixture": True})
    ledger = tmp_path / "ledger.csv"
    _ledger(ledger)
    return ledger, tmp_path / "summary.json"


def test_summary_is_marked_as_a_ceiling_and_binds_the_ledger(summary_inputs):
    ledger, output = summary_inputs
    assert evaluate_action_ledger.main(["--ledger", str(ledger), "--output", str(output)]) == 0
    summary = json.loads(output.read_text())
    assert summary["status"] == "oracle_ceiling_not_implementable"
    assert summary["ledger_sha256"] == sha256_file(ledger)
    assert "do not treat" in summary["next_required_result"]


def test_summary_picks_the_highest_utility_action_for_every_state(summary_inputs):
    ledger, output = summary_inputs
    evaluate_action_ledger.main(["--ledger", str(ledger), "--output", str(output)])
    summary = json.loads(output.read_text())
    assert summary["action_mix"] == {"resolution:64": 3, "stop": 1}
    assert summary["oracle"]["n"] == 4 and summary["oracle"]["accuracy"] == 1.0
    assert summary["oracle"]["accuracy_gain"] == 0.75 and summary["oracle"]["helpful_rate"] == 0.75


def test_summary_refuses_a_ledger_without_a_stop_row_contract(summary_inputs):
    ledger, output = summary_inputs
    table = pd.read_csv(ledger)
    table[table["action_kind"] != "STOP"].to_csv(ledger, index=False)
    with pytest.raises(ValueError):
        evaluate_action_ledger.main(["--ledger", str(ledger), "--output", str(output)])
    assert not output.exists()
