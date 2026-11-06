"""v5 holds out only never-scored sources and keeps the classifiers' anomaly supply."""

import pytest

from activevision.experiments import visa_v5_plan as v5


def _row(name, label):
    return {"path": f"D:/x/images/c/{name}.JPG", "source_sha256": name, "label": label, "category": "c"}


def _splits():
    train = [_row(f"tn{i}", 0) for i in range(40)] + [_row(f"ta{i}", 1) for i in range(9)]
    val = [_row(f"vn{i}", 0) for i in range(10)] + [_row(f"va{i}", 1) for i in range(7)]
    return {"train": train, "val": val, "development": [_row("dn", 0), _row("da", 1)],
            "calibration": [_row(f"cn{i}", 0) for i in range(20)] + [_row(f"ca{i}", 1) for i in range(15)]}


def _scored(splits):
    # Everything evaluated earlier, plus the exposed training anomalies; 8 anomalies stay clean.
    scored = {r["source_sha256"] for name in ("development", "calibration") for r in splits[name]}
    return scored | {f"ta{i}" for i in range(8)} | {f"tn{i}" for i in range(20)}


def test_hold_out_takes_every_clean_anomaly_and_ranked_clean_normals():
    splits = _splits()
    scored = _scored(splits)
    result, holdout = v5.split_category(splits, scored)
    held = {r["source_sha256"] for r in holdout}
    assert sum(r["label"] for r in holdout) == v5.HOLDOUT_ANOMALIES
    assert len(holdout) == v5.HOLDOUT_ANOMALIES + v5.HOLDOUT_NORMALS and not held & scored
    assert {r["source_sha256"] for r in holdout if r["label"] == 1} == {"ta8"} | {f"va{i}" for i in range(7)}
    remaining = {r["source_sha256"] for rows in result.values() for r in rows}
    assert not held & remaining


def test_fresh_anomalies_move_into_the_classifier_pool_and_out_of_fitting():
    splits = _splits()
    result, _ = v5.split_category(splits, _scored(splits))
    moved = {r["source_sha256"] for r in splits["calibration"]} - {r["source_sha256"] for r in result["calibration"]}
    classifier = {r["source_sha256"] for name in ("train", "val") for r in result[name]}
    assert len(moved) == v5.MOVED_FRESH_ANOMALIES and moved <= classifier
    assert all(r["label"] == 1 for r in splits["calibration"] if r["source_sha256"] in moved)
    anomalies = [r for name in ("train", "val") for r in result[name] if r["label"] == 1]
    # 9 + 7 earlier anomalies, minus the 8 held out, plus the 12 moved.
    assert len(anomalies) == 20 and sum(r["label"] for r in result["val"]) == 4
    assert result["development"] == splits["development"]


def test_split_is_deterministic():
    splits = _splits()
    assert v5.split_category(splits, _scored(splits)) == v5.split_category(splits, _scored(splits))


def test_an_unexpected_clean_anomaly_supply_is_refused():
    splits = _splits()
    with pytest.raises(ValueError, match="never-scored supply"):
        v5.split_category(splits, _scored(splits) - {"ta0"})


def test_confirmation_ids_follow_the_image_path():
    assert v5._confirmation_id("D:/a/images/candle/Data/Images/Anomaly/001.JPG") == "visa:candle/Data/Images/Anomaly/001.JPG"


def test_training_requires_authorization(tmp_path):
    with pytest.raises(ValueError, match="authorize-training"):
        v5.run(tmp_path / "plan.json", False)
