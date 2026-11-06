"""r1 holds out never-scored sources, gates restoration honestly and cannot pass vacuously."""

import json

import numpy as np
import pandas as pd
import pytest

from activevision.calibration import Calibration
from activevision.experiments import restoration_r1 as r1


def _row(name, label, synthetic=False):
    return {"path": f"D:/x/mvtec_raw/c/{name}.png", "mask_path": None, "label": label, "defect_type": "d",
            "category": "c", "synthetic": synthetic, "source_sha256": name}


def _splits():
    train = [_row(f"tn{i}", 0) for i in range(60)] + [_row(f"ta{i}", 1) for i in range(15)]
    val = [_row(f"vn{i}", 0) for i in range(15)] + [_row(f"va{i}", 1) for i in range(4)] + [_row("syn", 1, True)]
    calibration = [_row(f"cn{i}", 0) for i in range(40)] + [_row(f"ca{i}", 1) for i in range(20)]
    return {"train": train, "val": val, "calibration": calibration}


def test_hold_out_takes_the_lowest_ranked_real_sources_and_leaves_development_alone():
    splits = _splits()
    result, holdout = r1.split_category(splits)
    held = {r["source_sha256"] for r in holdout}
    assert sum(r["label"] for r in holdout) == r1.HOLDOUT_ANOMALIES
    assert len(holdout) == r1.HOLDOUT_NORMALS + r1.HOLDOUT_ANOMALIES and "syn" not in held
    anomalies = sorted((r for r in splits["train"] + splits["val"] if r["label"] == 1 and not r["synthetic"]),
                       key=lambda r: r1._rank(r["source_sha256"]))
    assert {r["source_sha256"] for r in holdout if r["label"]} == {r["source_sha256"] for r in anomalies[:8]}
    classifier = {r["source_sha256"] for n in ("train", "val") for r in result[n]}
    assert not held & classifier and result["development"] == splits["calibration"]
    assert len(classifier) + len(held) == len(splits["train"]) + len(splits["val"])
    assert r1.split_category(splits) == (result, holdout)


def test_too_few_never_scored_anomalies_is_refused():
    splits = _splits()
    splits["train"] = [r for r in splits["train"] if r["label"] == 0]
    splits["val"] = [r for r in splits["val"] if r["label"] == 0]
    with pytest.raises(ValueError, match="too few"):
        r1.split_category(splits)


def test_scored_sources_read_hashes_and_paths(tmp_path):
    pd.DataFrame({"source_sha256": ["a"], "x": [1]}).to_csv(tmp_path / "one.csv", index=False)
    pd.DataFrame({"sample_path": ["D:/q/b.png"]}).to_csv(tmp_path / "two.csv", index=False)
    pd.DataFrame({"category": ["c"]}).to_csv(tmp_path / "three.csv", index=False)
    hashes, paths = r1.scored_sources([tmp_path / n for n in ("one.csv", "two.csv", "three.csv")])
    assert hashes == {"a"} and paths == {r1._normal_path("D:/q/b.png")}


def test_degradation_seed_is_stable_and_condition_specific():
    assert r1.degradation_seed("s", "blur", 4) == r1.degradation_seed("s", "blur", 4)
    assert len({r1.degradation_seed("s", a, s) for a, s in r1.CONDITIONS}) == len(r1.CONDITIONS)
    assert len(r1.CONDITIONS) == 11


def test_features_see_darkness_blur_and_blocks():
    rng = np.random.default_rng(0)
    texture = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    dark = (texture * 0.2).astype(np.uint8)
    blurred = np.repeat(np.repeat(texture[::8, ::8], 8, axis=0), 8, axis=1)
    smooth = np.tile(np.linspace(0, 255, 128, dtype=np.uint8)[None, :, None], (128, 1, 3))
    base, low, blocky, ramp = (r1.view_features(v) for v in (texture, dark, blurred, smooth))
    assert low["luma_mean"] < base["luma_mean"]
    assert blocky["blockiness"] > ramp["blockiness"]
    assert set(base) == set(r1.FEATURES) - {"before_prob", "before_confidence", "before_entropy"}


def test_outcome_rows_charge_each_action_its_price():
    prices = {"stop": 0.0, **{k: 1.1568 for k in r1.CLASSICAL}, "esrgan": 12.7735}
    probs = {"stop": 0.4, "classical:clahe": 0.9, "classical:unsharp": 0.1, "classical:bilateral": 0.4,
             "classical:default": 0.6, "esrgan": 0.95}
    rows = pd.DataFrame(r1.outcome_rows({"state_id": "s"}, 1, probs, Calibration(), prices)).set_index("action_key")
    assert rows.loc["stop", "before_correct"] == 0 and rows.loc["stop", "expected_utility"] == 0
    assert rows.loc["classical:clahe", "helpful"] == 1
    assert rows.loc["classical:clahe", "expected_utility"] == pytest.approx(1 - 0.05 * 1.1568)
    assert rows.loc["esrgan", "expected_utility"] == pytest.approx(1 - 0.05 * 12.7735)
    assert rows.loc["classical:unsharp", "harmful"] == 0  # already wrong: no harm possible


def test_costs_follow_the_ledger_price_file(tmp_path):
    path = tmp_path / "tier_costs.json"
    path.write_text(json.dumps({"tier_costs": {"CLASSICAL": 0.5, "SUPER_RESOLUTION": 10.0, "GENERATIVE": 99}}))
    prices = r1.costs(path)
    assert prices["stop"] == 0 and prices["classical:default"] == 1.5 and prices["esrgan"] == 11.0


def _ledger(sources=200, help_dark=True, seed=0):
    """Synthetic development rows: CLAHE fixes dark states; everything else is neutral or harmful."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(sources):
        label = int(s % 3 == 0)
        for axis, severity in r1.CONDITIONS:
            dark = axis == "lowlight" and severity > 0
            features = {"before_prob": rng.uniform(), "before_confidence": rng.uniform(.5, 1),
                        "before_entropy": rng.uniform(0, .7), "luma_mean": rng.uniform(.02, .1) if dark else rng.uniform(.3, .7),
                        "luma_std": rng.uniform(), "log_laplacian_var": rng.normal(), "noise_mad": rng.uniform(),
                        "blockiness": rng.uniform(.9, 1.1)}
            before = 0 if dark else 1
            for action in r1.ACTIONS:
                if action == "stop":
                    after = before
                elif action == "classical:clahe":
                    after = 1 if (dark and help_dark) else before
                else:
                    after = 0 if rng.uniform() < .3 else before
                cost = 0.0 if action == "stop" else (12.7735 if action == "esrgan" else 1.1568)
                rows.append({"state_id": f"{s}:{axis}:{severity}", "source_sha256": f"src{s}", "category": f"c{s % 4}",
                             "label": label, "axis": axis, "severity": severity, **features, "action_key": action,
                             "before_correct": before, "after_correct": after, "helpful": int(after > before),
                             "harmful": int(after < before), "incremental_cost": cost,
                             "expected_utility": after - before - 0.05 * cost})
    return pd.DataFrame(rows)


def test_penalty_choice_finds_a_gate_that_restores_only_dark_states():
    rows = _ledger()
    chosen, records = r1.choose_penalty(rows)
    assert chosen is not None
    record = next(r for r in records if r["lambda"] == chosen)
    assert record["restoration_rate"] >= r1.MIN_OOF_RESTORE_RATE and record["useful"]
    models = r1.fit_models(rows)
    selected = r1.select(models, rows, chosen)
    restored = selected[selected.action_key != "stop"]
    # Boosting overshoots slightly positive on a handful of noise states; nearly all picks are dark CLAHE.
    on_target = (restored.action_key == "classical:clahe") & (restored.axis == "lowlight")
    dark_states = selected[(selected.axis == "lowlight") & (selected.severity > 0)]
    assert on_target.mean() > .95 and on_target.sum() >= .9 * len(dark_states)


def test_development_no_go_when_restoration_never_helps():
    chosen, records = r1.choose_penalty(_ledger(sources=100, help_dark=False))
    assert chosen is None and not any(r["qualifies"] for r in records)


def test_a_gate_that_never_restores_cannot_pass():
    rows = _ledger(sources=40)
    selected = rows[rows.action_key == "stop"]
    metrics = r1.evaluate(rows, selected)
    assert metrics["restoration_rate"] == 0 and metrics["restoration_harm_reduction"] == 0
    result = r1.verdict(metrics)
    assert result["status"] == "RESTORATION_NO_GO" and not result["restoration_claim_authorized"]
    failed = {c["name"] for c in result["checks"] if not c["passed"]}
    assert {"restoration_harm_reduction", "restoration_rate", "restoration_usefulness"} <= failed


def test_verdict_passes_only_when_every_check_passes():
    metrics = {"gain_over_stop": .02, "harmful_action_rate": .01, "restoration_harm_reduction": .9,
               "restoration_rate": .1, "min_restorations_per_category": 5, "selected_restoration_net_utility": .5,
               "selected_restoration_helpful_rate": .6, "selected_restoration_harmful_rate": .02, "sources": 300}
    assert r1.verdict(metrics)["status"] == "RESTORATION_GO"
    assert r1.verdict({**metrics, "harmful_action_rate": .11})["status"] == "RESTORATION_NO_GO"
    assert r1.verdict({**metrics, "sources": 299})["status"] == "RESTORATION_NO_GO"


def test_evaluate_requires_one_action_per_state():
    rows = _ledger(sources=5)
    with pytest.raises(ValueError, match="one action per state"):
        r1.evaluate(rows, rows[rows.action_key == "stop"].iloc[:-1])


def test_validate_rows_rejects_a_missing_action():
    rows = _ledger(sources=2)
    with pytest.raises(ValueError, match="one row per action"):
        r1.validate_rows(rows[~((rows.state_id == rows.state_id.iloc[0]) & (rows.action_key == "esrgan"))])


def test_bootstrap_brackets_the_point_estimate():
    rows = _ledger(sources=60)
    selected = rows[rows.action_key == "stop"]
    interval = r1.bootstrap(rows, selected, draws=200)
    assert interval["gain"]["low"] <= 0 <= interval["gain"]["high"]


def test_gpu_stages_require_authorization(tmp_path):
    with pytest.raises(ValueError, match="authorize-training"):
        r1.run(tmp_path / "plan.json", False)
    with pytest.raises(ValueError, match="authorize-confirmation"):
        r1.confirm(tmp_path / "seal.json", tmp_path / "out", authorize=False)
    with pytest.raises(ValueError, match="authorize-diffusion"):
        r1.describe_diffusion(tmp_path / "plan.json", tmp_path / "seal.json", authorize=False)


def test_cost_arithmetic_rules_out_diffusion_and_almost_rules_out_gan(tmp_path):
    # The resident prices in outputs/mvtec/tier_costs.json, which CI does not have.
    path = tmp_path / "tier_costs.json"
    path.write_text(json.dumps({"tier_costs": {"CLASSICAL": 0.1568, "SUPER_RESOLUTION": 11.7735, "GENERATIVE": 541.673}}))
    prices = r1.costs(path)
    assert 1 - r1.COST_WEIGHT * prices["esrgan"] < .4
    assert r1.COST_WEIGHT * prices["classical:default"] < .06
