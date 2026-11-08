"""g2 binds g1's frozen pools, adds a 512 px second look, and still cannot pass vacuously."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.decision.protocol import GoNoGoRules
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g2 as g2

PRICES = {"classical:clahe": (.06, .22), "classical:unsharp": (.05, .17), "classical:bilateral": (.08, .29),
          "classical:default": (.19, .69)}
G1_COSTS = {"reinspect_pass": 1.12,
            "restoration": {f"{k}@{size}": p for k, pair in PRICES.items() for size, p in zip((g1.LOOK, g1.REINSPECT), pair)}}
COSTS = {"restoration": G1_COSTS["restoration"], "second_pass": 1.0}
SMALL = {"holdout": (2, 1), "calibration": (2, 1), "development": (2, 1)}


def test_centred_confidence_maps_each_threshold_to_one_half():
    t = np.array([.36, .5, .56])
    assert np.allclose(g2.centred(t, t), .5)
    assert np.allclose(g2.centred(np.zeros(3), t), 1.) and np.allclose(g2.centred(np.ones(3), t), 1.)
    p = np.linspace(0, 1, 101)
    for threshold in (.36, .56):
        conf = g2.centred(p, threshold)
        assert (conf >= .5).all() and (conf <= 1).all()
        below, above = p < threshold, p >= threshold
        assert (np.diff(conf[below]) < 0).all() and (np.diff(conf[above]) > 0).all()
    assert np.allclose(g2.centred(p, .5), np.maximum(p, 1 - p))


def _first_rows(sources, category, threshold, seed=0):
    """g1-layout outcome rows, both view sizes, with predictions made at ``threshold``."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in sources:
        for axis, severity in g1.CONDITIONS:
            row = {"state_id": g1.state_id(s["source_sha256"], axis, severity), "source_sha256": s["source_sha256"],
                   "category": category, "split": "development", "axis": axis, "severity": severity,
                   "label": int(s["label"]), **{f: float(rng.uniform()) for f in g1.FEATURES}}
            for key in g1.OUTCOME_KEYS:
                p = float(rng.uniform())
                y = int(p >= threshold)
                row.update({f"{key}|prob": p, f"{key}|pred": y, f"{key}|correct": int(y == s["label"]),
                            f"{key}|conf": max(p, 1 - p)})
            rows.append(row)
    return pd.DataFrame(rows)


def _second_rows(first, threshold, seed=1):
    prob = np.random.default_rng(seed).uniform(size=len(first))
    return pd.DataFrame({"state_id": first.state_id, "prob": prob, "pred": (prob >= threshold).astype(int)})


def test_compose_centres_confidence_and_aligns_the_second_look():
    sources = [{"source_sha256": f"s{i}", "label": i % 2} for i in range(6)]
    first = _first_rows(sources, "Copper_Stator", .4)
    second = _second_rows(first, .6).sample(frac=1, random_state=0)
    w = g2.compose(first, second, {"Copper_Stator": .4}, {"Copper_Stator": .6})
    g2.validate_ledger(w)
    assert not any(c.endswith(f"@{g1.REINSPECT}|prob") for c in w)
    for key in g2.FIRST_KEYS:
        assert np.allclose(w[f"{key}|conf"], g2.centred(first[f"{key}|prob"], .4))
        assert ((w[f"{key}|conf"] > .5) | np.isclose(w[f"{key}|prob"], .4)).all()
    assert np.allclose(w[f"none@{g1.LOOK}|rawconf"], first[f"none@{g1.LOOK}|conf"])
    expected = second.set_index("state_id").loc[w.state_id]
    assert np.allclose(w[f"{g2.SECOND_KEY}|prob"], expected.prob)
    assert (w[f"{g2.SECOND_KEY}|correct"] == (expected.pred.to_numpy() == w.label)).all()
    assert np.allclose(w[f"{g2.SECOND_KEY}|conf"], g2.centred(expected.prob, .6))
    with pytest.raises(ValueError, match="state for state"):
        g2.compose(first, second.iloc[1:], {"Copper_Stator": .4}, {"Copper_Stator": .6})
    with pytest.raises(ValueError, match="state for state"):
        g2.compose(first, pd.concat([second, second.iloc[:1]]), {"Copper_Stator": .4}, {"Copper_Stator": .6})


class _MeanRunner:
    """Probability = mean pixel of the image, so every outcome can be traced to its image."""

    def predict(self, batch):
        return SimpleNamespace(prob=batch.mean(dim=(1, 2, 3)).numpy())


class _Identity:
    def apply(self, raw):
        return raw

    def predict(self, raw):
        return (raw >= .5).astype(int)


def test_second_look_sees_the_same_degraded_capture_at_512_px(tmp_path):
    from PIL import Image
    from activevision.data.mvtec import to_tensor
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 256, (600, 640, 3), dtype=np.uint8)).save(tmp_path / "s.png")
    table = g2.second_outcomes(_MeanRunner(), _Identity(), [{"path": str(tmp_path / "s.png"), "source_sha256": "sha"}])
    assert list(table.state_id) == [g1.state_id("sha", a, s) for a, s in g1.CONDITIONS]
    source = g1.source_image(tmp_path / "s.png")
    for (axis, severity), prob in zip(g1.CONDITIONS, table.prob):
        image = g1.degraded(source, "sha", axis, severity)
        assert image.shape == (g2.SECOND, g2.SECOND, 3)
        assert prob == pytest.approx(float(to_tensor(image).mean()), abs=1e-6)


def _cache(root, rows, rng):
    from PIL import Image
    for row in rows:
        g1.cache_path(root, row).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(g1.cache_path(root, row))


def test_training_views_vary_by_epoch_and_validation_views_are_fixed(tmp_path):
    rows = [{"category": "c", "source_sha256": f"s{i}", "label": i % 2} for i in range(22)]
    _cache(tmp_path, rows, np.random.default_rng(0))
    train, val = g2.SecondViews(rows, tmp_path, True), g2.SecondViews(rows, tmp_path, False)
    first = [train.sample(i) for i in range(len(rows))]
    assert first == [train.sample(i) for i in range(len(rows))]
    train.set_epoch(1)
    assert first != [train.sample(i) for i in range(len(rows))]
    assert len({s[:2] for s in first}) > 3 and len({s[2] for s in first}) == len(rows)
    assert [val.sample(i) for i in range(11)] == [(a, s, None, False, False) for a, s in g1.CONDITIONS]
    item = train[0]
    assert tuple(item["image"].shape) == (3, g2.SECOND, g2.SECOND) and item["label"] == 0
    assert train.image_size == g2.SECOND and not hasattr(train, "set_resolution")


def test_epoch_reaches_persistent_workers(tmp_path):
    import torch
    from torch.utils.data import DataLoader
    rows = [{"category": "c", "source_sha256": f"s{i}", "label": 0} for i in range(2)]
    _cache(tmp_path, rows, np.random.default_rng(0))
    data = g2.SecondViews(rows, tmp_path, True)
    loader = DataLoader(data, batch_size=2, num_workers=1, persistent_workers=True)
    seen = []
    for epoch in (0, 1):
        data.set_epoch(epoch)
        batch = next(iter(loader))["image"]
        assert torch.equal(batch, torch.stack([data[0]["image"], data[1]["image"]]))
        seen.append(batch)
    assert not torch.equal(*seen)


def _ledger(sources=120, seed=0, categories=g1.CATEGORIES, dark_helps=True):
    """A g2 ledger with four kinds of state, all at threshold 0.5.

    Dark states: only CLAHE fixes the first look; the second look does not. Unsure states sit
    near the threshold and the second look fixes them. Murky states are moderately confident;
    the second look fixes the third that are wrong and breaks the rest. With a third of sources
    anomalous, a murky first look that says "anomalous" is wrong half the time and one that says
    "normal" a fifth of the time, so no gate gains by re-inspecting them, but the hindsight
    oracle does. The rest are confidently right.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(sources):
        label, category = int(s % 3 == 0), categories[s % len(categories)]
        for axis, severity in g1.CONDITIONS:
            dark = axis == "lowlight" and severity > 0
            draw = rng.uniform()
            unsure, murky = draw < .2, .2 <= draw < .44
            concealed = murky and rng.uniform() < 1 / 3
            margin = rng.uniform(0, .08) if unsure else rng.uniform(.15, .25) if murky else rng.uniform(.3, .5)
            row = {"state_id": f"{s}:{axis}:{severity}", "source_sha256": f"src{s}", "category": category,
                   "label": label, "axis": axis, "severity": severity, "first_threshold": .5, "second_threshold": .5,
                   "luma_mean": rng.uniform(.02, .08) if dark else rng.uniform(.3, .7), "luma_std": rng.uniform(),
                   "log_laplacian_var": rng.normal(), "noise_mad": rng.uniform(), "blockiness": rng.uniform(.9, 1.1)}
            for r in g2.RESTORATIONS:
                fixed = dark and dark_helps and r == "classical:clahe"
                correct = 1 if fixed else 0 if dark or unsure or concealed else 1
                if r not in ("none", "classical:clahe") and rng.uniform() < .2:
                    correct = 0
                pred = label if correct else 1 - label
                prob = .5 + margin if pred else .5 - margin
                row.update({f"{r}@{g1.LOOK}|prob": prob, f"{r}@{g1.LOOK}|pred": pred,
                            f"{r}@{g1.LOOK}|correct": correct, f"{r}@{g1.LOOK}|conf": .5 + margin})
            row[f"none@{g1.LOOK}|rawconf"] = row[f"none@{g1.LOOK}|conf"]
            second = 0 if dark or (murky and not concealed) else 1
            pred = label if second else 1 - label
            margin = rng.uniform(.3, .5) if second else rng.uniform(0, .2)
            row.update({f"{g2.SECOND_KEY}|prob": .5 + margin if pred else .5 - margin, f"{g2.SECOND_KEY}|pred": pred,
                        f"{g2.SECOND_KEY}|correct": second, f"{g2.SECOND_KEY}|conf": .5 + margin})
            rows.append(row)
    return pd.DataFrame(rows)


def test_ledger_validation_catches_missing_states():
    w = _ledger(sources=7)
    g2.validate_ledger(w)
    with pytest.raises(ValueError, match="states"):
        g2.validate_ledger(w.iloc[1:])
    with pytest.raises(ValueError, match="misses"):
        g2.validate_ledger(w.drop(columns="second_threshold"))


def test_policy_restores_dark_states_and_reinspects_only_unsure_ones():
    w = _ledger()
    applied = g2.Policy.fit(w, COSTS, 1.).apply(w, COSTS)
    dark = ((w.axis == "lowlight") & (w.severity > 0)).to_numpy()
    unsure = (w[f"none@{g1.LOOK}|conf"] < .58).to_numpy() & ~dark
    murky = ((w[f"none@{g1.LOOK}|conf"] > .64) & (w[f"none@{g1.LOOK}|conf"] < .76)).to_numpy() & ~dark
    assert (applied.restoration[dark] == "classical:clahe").mean() > .9
    assert (applied.restoration[~dark] != "none").mean() < .3
    assert applied.reinspect[unsure].mean() > .9 and applied.reinspect[murky].mean() < .35  # in-sample noise
    cascade_rule = g2.Cascade.fit(w, COSTS)
    cascade = cascade_rule.apply(w, COSTS)
    assert (cascade.restoration == "none").all() and cascade_rule.tau == .6
    metrics = g2.evaluate(w, applied, cascade, COSTS, 1 / 3)
    assert metrics["gain_over_cascade"] > .1 and metrics["restoration_useful"]
    assert metrics["sequential_oracle_gain"] > 0  # out of fold it clears 0.03 (penalty test)
    assert (g2.oracle_utility(w, COSTS) >= applied.utility.to_numpy() - 1e-12).all()


def test_policy_never_reads_category_or_severity():
    w = _ledger()
    policy = g2.Policy.fit(w, COSTS, 1.)
    scrambled = w.assign(category="z", axis="clean", severity=0)
    left, right = policy.apply(w, COSTS), policy.apply(scrambled, COSTS)
    assert (left.restoration == right.restoration).all() and (left.reinspect == right.reinspect).all()
    assert (left.utility == right.utility).all()


def test_cascade_takes_the_stronger_confidence_definition():
    w = _ledger(sources=60)
    noise = np.random.default_rng(3).uniform(.5, 1., len(w))
    informative = w[f"none@{g1.LOOK}|conf"].to_numpy()
    raw_wins = w.assign(**{f"none@{g1.LOOK}|conf": noise, f"none@{g1.LOOK}|rawconf": informative})
    assert g2.Cascade.fit(raw_wins, COSTS).confidence == "raw"
    centred_wins = w.assign(**{f"none@{g1.LOOK}|rawconf": noise})
    assert g2.Cascade.fit(centred_wins, COSTS).confidence == "centred"


def test_each_step_pays_its_own_price():
    w = _ledger(sources=7)
    none = np.full(len(w), "none", dtype=object)
    always = g2.outcomes(w, none, np.ones(len(w), bool), COSTS)
    assert np.allclose(always.cost, COSTS["second_pass"])
    assert (always.final_correct == w[f"{g2.SECOND_KEY}|correct"]).all()
    assert np.allclose(always.final_conf, w[f"{g2.SECOND_KEY}|conf"])
    assert np.allclose(always.utility, always.final_correct - always.stop_correct - .05 * COSTS["second_pass"])
    never = g2.outcomes(w, none, np.zeros(len(w), bool), COSTS)
    assert (never.utility == 0).all() and (never.harm == 0).all()
    restored = np.full(len(w), "classical:default", dtype=object)
    both = g2.outcomes(w, restored, np.ones(len(w), bool), COSTS)
    assert np.allclose(both.cost, .19 + COSTS["second_pass"])
    target, harm = g2.reinspect_targets(w, restored, COSTS)
    first = w[f"classical:default@{g1.LOOK}|correct"].to_numpy()
    assert np.allclose(target, w[f"{g2.SECOND_KEY}|correct"] - first - .05)
    assert (harm == ((first == 1) & (w[f"{g2.SECOND_KEY}|correct"] == 0))).all()


def test_reinspection_features_use_the_chosen_look():
    w = _ledger(sources=7)
    restored = np.where(np.arange(len(w)) % 2, "classical:clahe", "none").astype(object)
    x = g2.reinspect_features(w, restored)
    assert x.shape == (len(w), len(g1.FEATURES) + 3)
    p = np.where(restored == "none", w[f"none@{g1.LOOK}|prob"], w[f"classical:clahe@{g1.LOOK}|prob"])
    assert np.allclose(x[:, -3], p) and np.allclose(x[:, -1], np.abs(p - .5))


def test_penalty_choice_qualifies_on_a_helpful_ledger_and_refuses_a_useless_one():
    chosen, records = g2.choose_penalty(_ledger(sources=210), COSTS, 1 / 3, lambdas=(0., 1.))
    assert chosen is not None and all(len(r["loco_gain_over_stop"]) == 7 for r in records)
    assert records[[r["lambda"] for r in records].index(chosen)]["deployment_feasibility"]["passed"]
    chosen, records = g2.choose_penalty(_ledger(sources=140, dark_helps=False), COSTS, 1 / 3, lambdas=(0., 1.))
    assert chosen is None and not any(r["qualifies"] for r in records)


def _applied(sources, error_rate, seed=0, names=None):
    rng = np.random.default_rng(seed)
    names = names or [f"s{i}" for i in range(sources)]
    n = len(names) * 5
    return pd.DataFrame({"source_sha256": np.repeat(names, 5),
                         "final_correct": (rng.uniform(size=n) >= error_rate).astype(int),
                         "final_conf": rng.uniform(.5, 1., n)})


def test_deployment_split_is_even_where_g1_rank_was_not():
    assert g2.deployment_feasibility(_applied(400, 0.))["passed"]
    failed = g2.deployment_feasibility(_applied(400, .3))
    assert not failed["passed"] and len(failed["halves"]) == 2
    import hashlib
    hashes = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(4000)]
    pooled = sorted(hashes, key=g1.rank)[:400]  # pools were filled from the lowest g1 ranks
    assert np.mean([int(g1.rank(h)[0], 16) < 8 for h in pooled]) == 1.
    assert .4 < np.mean([g2.half(h) for h in pooled]) < .6
    passed = g2.deployment_feasibility(_applied(0, 0., names=pooled))
    assert passed["passed"] and all(.4 < h["fit_states"] / 2000 < .6 for h in passed["halves"])


RULES = GoNoGoRules(min_gain_over_stop=.01, min_gain_over_cascade=.005, max_harmful_action_rate=.10,
                    min_restoration_harm_reduction=.25, min_restoration_state_coverage=.03,
                    min_restoration_states_per_category_profile=3, min_sequential_oracle_gain=.02,
                    max_test_selective_risk=.10, min_test_coverage=.50, require_all_category_folds=True)
FOLDS = {c: .02 for c in g1.CATEGORIES}
RISK = {"supported": True, "evaluation_selective_risk": .08, "evaluation_coverage": .6}


def _metrics(**overrides):
    base = {"mean_stop_correct": .7, "gain_over_stop": .05, "cascade_gain_over_stop": .03, "harmful_action_rate": .03,
            "restoration_harm_reduction": .5, "restoration_rate": .2, "min_restorations_per_category": 10,
            "sequential_oracle_gain": .1, "sources": 1050, "restoration_useful": True}
    return {**base, **overrides}


def test_verdict_runs_the_frozen_gate_under_g2_names():
    passed = g2.verdict(_metrics(), FOLDS, RISK, RULES)
    assert passed["status"] == "CAD3_G2_RESEARCH_AND_DEPLOYMENT_GO" and len(passed["checks"]) == 11
    blocked = g2.verdict(_metrics(), FOLDS, {**RISK, "evaluation_coverage": .4}, RULES)
    assert blocked["status"] == "CAD3_G2_RESEARCH_GO_DEPLOYMENT_BLOCKED"
    assert g2.verdict(_metrics(gain_over_stop=.009), FOLDS, RISK, RULES)["status"] == "CAD3_G2_RESEARCH_NO_GO"


def test_gpu_stages_require_authorization(tmp_path):
    with pytest.raises(ValueError, match="authorize-training"):
        g2.run(tmp_path / "plan.json", False)
    with pytest.raises(ValueError, match="authorize-confirmation"):
        g2.confirm(tmp_path / "seal.json", tmp_path / "out", authorize=False)


def _tree(root):
    from PIL import Image
    rng = np.random.default_rng(0)
    for category in g1.DATASET_CATEGORIES:
        for folder, count in (("train/good", 9), ("test/good", 2), ("test/dent", 7)):
            (root / category / folder).mkdir(parents=True, exist_ok=True)
            for i in range(count):
                Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(root / category / folder / f"{i:03d}.png")


@pytest.fixture
def frozen_g1(monkeypatch, tmp_path):
    """A prepared g1 directory with a development ledger and dummy classifiers, as g2 finds it."""
    from activevision.artifacts import atomic_write_csv, sha256_file
    monkeypatch.setattr(g1, "COUNTS", SMALL)
    monkeypatch.setattr(g1, "SIZES", {c: (32, 32) for c in g1.CATEGORIES})
    monkeypatch.setattr(g1, "CACHE_WORKERS", 1)
    _tree(tmp_path / "data")
    first = tmp_path / "g1"
    first.mkdir()
    (first / "costs.json").write_text(json.dumps(G1_COSTS))
    plan = g1.prepare(tmp_path / "data", first)
    rows = pd.concat([_first_rows(plan["categories"][c]["development"], c, .5, seed=i)
                      for i, c in enumerate(g1.CATEGORIES)], ignore_index=True)
    atomic_write_csv(first / "development_ledger.csv", rows)
    (first / "runner_contract.json").write_text("{}")
    for category in g1.CATEGORIES:
        g1.checkpoint_path(first, category).write_bytes(category.encode())
    (first / "status.json").write_text(json.dumps({"status": "G1_DEVELOPMENT_READY",
                                                   "ledger_sha256": sha256_file(first / "development_ledger.csv")}))
    monkeypatch.setattr(g2, "G1", first)
    out = tmp_path / "g2"
    out.mkdir()
    (out / "costs.json").write_text(json.dumps({"second_pass": 1.0, "training_batch": 16, "learning_rate": 5e-4}))
    return SimpleNamespace(root=tmp_path, g1=first, out=out, g1_plan=plan)


def test_plan_binds_g1_and_refuses_any_change(frozen_g1):
    out, first = frozen_g1.out, frozen_g1.g1
    plan = g2.write_plan(out)
    assert set(plan["g1"]) == {"plan.json", "costs.json", "development_ledger.csv", "runner_contract.json"}
    assert plan["holdout_sources"] == 21 and plan["holdout_mix"] == pytest.approx(1 / 3)
    assert g2.prices(out) == COSTS
    g2.verify(out / "plan.json")
    with pytest.raises(FileExistsError):
        g2.write_plan(out)
    with pytest.raises(ValueError, match="before the plan"):
        g2.costs(out)
    for path, match in ((first / "development_ledger.csv", "development_ledger.csv changed"),
                        (g1.checkpoint_path(first, "Iron_Stator"), "g1 classifiers changed"),
                        (out / "costs.json", "costs changed")):
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match=match):
            g2.verify(out / "plan.json")
        path.write_bytes(original)
    g2.verify(out / "plan.json")


def test_plan_needs_costs_and_a_ready_g1(frozen_g1):
    out, first = frozen_g1.out, frozen_g1.g1
    costs = (out / "costs.json").read_text()
    (out / "costs.json").unlink()
    with pytest.raises(ValueError, match="measure costs first"):
        g2.write_plan(out)
    (out / "costs.json").write_text(costs)
    (first / "status.json").write_text(json.dumps({"status": "G1_RESERVED_NOT_TRAINED"}))
    with pytest.raises(ValueError, match="not ready"):
        g2.write_plan(out)


def test_run_trains_second_looks_and_composes_development(frozen_g1, monkeypatch):
    from activevision.artifacts import atomic_write_json, sha256_file
    out = frozen_g1.out
    g2.write_plan(out)
    plan_path = out / "plan.json"
    monkeypatch.setattr(g2, "_runtime", lambda p: (*g2.verify(p), SimpleNamespace(device="cpu")))
    trained = []

    def fake_train(directory, g1_plan, category, config, plan_hash, batch, learning_rate):
        assert (batch, learning_rate) == (16, 5e-4) and plan_hash == sha256_file(plan_path)
        trained.append(category)
        g1.checkpoint_path(directory, category).write_bytes(b"second " + category.encode())
        atomic_write_json(g1.checkpoint_path(directory, category).with_suffix(".json"), {"plan_sha256": plan_hash})
    monkeypatch.setattr(g2, "train_second", fake_train)
    monkeypatch.setattr(g2.r1, "load_classifier", lambda *args: (None, None))
    monkeypatch.setattr(g2, "second_outcomes", lambda runner, calibration, sources: _second_rows(
        pd.DataFrame({"state_id": [g1.state_id(s["source_sha256"], a, v) for s in sources for a, v in g1.CONDITIONS]}), .5))
    monkeypatch.setattr(g2, "first_thresholds", lambda: {c: .5 for c in g1.CATEGORIES})
    monkeypatch.setattr(g2, "second_thresholds", lambda directory=None: {c: .5 for c in g1.CATEGORIES})
    status = g2.run(plan_path, authorize_training=True)
    assert status["status"] == "G2_DEVELOPMENT_READY" and status["states"] == 21 * len(g1.CONDITIONS)
    assert trained == list(g1.CATEGORIES)
    g2.validate_ledger(pd.read_csv(out / "development_ledger.csv"))
    assert g2.run(plan_path, authorize_training=True)["ledger_sha256"] == status["ledger_sha256"]
    assert trained == list(g1.CATEGORIES)  # nothing retrained on a resumed run


def _fake_rows(sources, category, seed):
    """Synthetic g2 rows for the given sources, in the ledger's layout."""
    w = _ledger(sources=len(sources), seed=seed, categories=(category,))
    ids = {f"src{i}": s["source_sha256"] for i, s in enumerate(sources)}
    labels = {s["source_sha256"]: int(s["label"]) for s in sources}
    w["source_sha256"] = w.source_sha256.map(ids)
    w["state_id"] = w.source_sha256 + ":" + w.axis + ":" + w.severity.astype(str)
    return w.assign(label=w.source_sha256.map(labels))


def test_fit_calibrate_seal_and_confirm_run_end_to_end(frozen_g1, monkeypatch):
    from activevision.artifacts import atomic_write_csv, sha256_file
    out, root = frozen_g1.out, frozen_g1.root
    policy_dir, seal_path = root / "policy", root / "seal.json"
    g2.write_plan(out)
    plan_path = out / "plan.json"
    development = _ledger(sources=210).assign(source_sha256=lambda f: "dev" + f.source_sha256,
                                              state_id=lambda f: "dev" + f.state_id)
    atomic_write_csv(out / "development_ledger.csv", development)
    (out / "status.json").write_text(json.dumps({"status": "G2_DEVELOPMENT_READY",
                                                 "ledger_sha256": sha256_file(out / "development_ledger.csv")}))
    choose = g2.choose_penalty
    monkeypatch.setattr(g2, "choose_penalty", lambda w, c, m: choose(w, c, m, lambdas=(1.,)))
    fitted = g2.fit(plan_path, policy_dir)
    assert fitted["status"] == "DEVELOPMENT_POLICY_CHOSEN" and fitted["lambda"] == 1.
    policy = json.loads((policy_dir / "policy.json").read_text())
    assert policy["costs"] == COSTS and policy["cascade"]["tau"] == .6
    with pytest.raises(FileExistsError):
        g2.fit(plan_path, policy_dir)

    monkeypatch.setattr(g2, "_runtime", lambda p: (*g2.verify(p), SimpleNamespace(device="cpu")))
    (out / "runner_contract.json").write_text(json.dumps(g2._contract(plan_path)))

    def fake_outcomes(path, config, split, sources_for, blocks):
        if split == "calibration":
            assert blocks == out
            return _ledger(sources=150, seed=1).assign(source_sha256=lambda f: "cal" + f.source_sha256,
                                                       state_id=lambda f: "cal" + f.state_id)
        assert split == "holdout" and blocks == root / "confirmation"
        return pd.concat([_fake_rows(sources_for(c), c, seed=2 + i) for i, c in enumerate(g1.CATEGORIES)],
                         ignore_index=True)
    monkeypatch.setattr(g2, "_outcomes_for", fake_outcomes)
    review = g2.calibrate(plan_path, policy_dir)
    assert review["status"] == "CALIBRATION_PASS" and review["threshold"]["coverage"] >= .55

    for category in g1.CATEGORIES:
        g1.checkpoint_path(out, category).write_bytes(b"second " + category.encode())
    sealed = g2.seal(plan_path, policy_dir, seal_path)
    assert sealed["lambda"] == 1. and len(sealed["source_hashes"]) == 21 and not sealed["deployment_authorized"]
    assert {"g1_plan", "g1_development_ledger", "g1_costs", "costs", "labels"} <= set(sealed["files"])
    assert sealed["first_classifiers"] != sealed["second_classifiers"]

    result = g2.confirm(seal_path, root / "confirmation", root / "registry", authorize=True)
    assert result["status"].startswith("CAD3_G2_")
    assert result["metrics"]["sources"] == 21 and set(result["category_folds"]) == set(g1.CATEGORIES)
    assert len(result["checks"]) == 11 and result["risk"]["supported"]
    assert json.loads((root / "confirmation" / "result.json").read_text())["seal_sha256"] == sha256_file(seal_path)
    with pytest.raises(FileExistsError):
        g2.confirm(seal_path, root / "confirmation", root / "registry", authorize=True)


def test_seal_refuses_a_failed_calibration(frozen_g1, monkeypatch):
    out, root = frozen_g1.out, frozen_g1.root
    g2.write_plan(out)
    policy_dir = root / "policy"
    policy_dir.mkdir()
    monkeypatch.setattr(g2, "load_policy", lambda d: ({}, None))
    (policy_dir / "review.json").write_text(json.dumps({"status": "CALIBRATION_NO_GO"}))
    with pytest.raises(ValueError, match="hold-out stays unread"):
        g2.seal(out / "plan.json", policy_dir, root / "seal.json")
    assert not (root / "seal.json").exists()
