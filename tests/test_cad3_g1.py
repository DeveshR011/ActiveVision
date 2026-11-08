"""g1 freezes its pools before scoring, never sees category or severity, and cannot pass vacuously."""

import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.decision.protocol import GoNoGoRules
from activevision.experiments import cad3_g1 as g1

PRICES = {"classical:clahe": (.06, .22), "classical:unsharp": (.05, .17), "classical:bilateral": (.08, .29),
          "classical:default": (.19, .69)}
COSTS = {"reinspect_pass": 1.12,
         "restoration": {f"{k}@{size}": p for k, pair in PRICES.items() for size, p in zip((g1.LOOK, g1.REINSPECT), pair)}}


def _sources(normals=420, anomalies=220, category="c"):
    return ([{"source_sha256": f"{category}n{i}", "label": 0, "path": f"n{i}"} for i in range(normals)]
            + [{"source_sha256": f"{category}a{i}", "label": 1, "path": f"a{i}"} for i in range(anomalies)])


def test_pools_take_fixed_counts_by_rank():
    rows = _sources()
    split = g1.split_category(rows)
    count = {p: (sum(r["label"] == 0 for r in v), sum(r["label"] == 1 for r in v)) for p, v in split.items()}
    assert count["holdout"] == (100, 50) and count["calibration"] == (80, 40) and count["development"] == (120, 60)
    assert count["val"] == (24, 14) and count["train"] == (96, 56)  # min(150, max(2, rest // 5))
    held = sorted((r for r in rows if r["label"] == 1), key=lambda r: g1.rank(r["source_sha256"]))[:50]
    assert {r["source_sha256"] for r in split["holdout"] if r["label"]} == {r["source_sha256"] for r in held}
    every = [r["source_sha256"] for v in split.values() for r in v]
    assert len(every) == len(set(every)) == len(rows)
    assert g1.split_category(rows) == split


def test_too_few_sources_are_refused():
    with pytest.raises(ValueError, match="too few"):
        g1.split_category(_sources(normals=420, anomalies=149))
    with pytest.raises(ValueError, match="too few classifier"):
        g1.split_category(_sources(normals=301, anomalies=220))


def test_exclusions_drop_copies_near_copies_other_sizes_and_unused_categories():
    def row(path, sha, dhash, category="Copper_Stator", size=(1024, 1024)):
        return {"path": path, "source_sha256": sha, "dhash": dhash, "category": category,
                "width": size[0], "height": size[1]}
    rows = [row("a", "s1", "d1"), row("b", "s1", "d1", category="Iron_Stator"), row("c", "s2", "d2"),
            row("d", "s3", "d2"), row("e", "s4", "d4", size=(1024, 352)),
            row("f", "s5", "d5", category="Aluminum_New_Middle_Frame", size=(500, 1024)), row("g", "s6", "d6")]
    assert g1.exclusions(rows) == {"a": "duplicate_content", "b": "duplicate_content", "c": "near_duplicate",
                                   "d": "near_duplicate", "e": "other_size", "f": "category_not_used"}
    assert set(g1.CATEGORIES) == set(g1.DATASET_CATEGORIES) - {"Aluminum_New_Middle_Frame"}


def test_difference_hash_ignores_encoding_but_sees_content(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "a.png")
    Image.fromarray(pixels).save(tmp_path / "b.png", compress_level=1)
    Image.fromarray(255 - pixels).save(tmp_path / "c.png")
    a, b, c = (g1.image_facts(tmp_path / f"{n}.png") for n in "abc")
    assert a["dhash"] == b["dhash"] != c["dhash"] and len(a["dhash"]) == 64
    assert (a["width"], a["height"]) == (64, 64)


def test_sources_are_shrunk_never_enlarged(tmp_path):
    from PIL import Image
    Image.fromarray(np.zeros((700, 600, 3), np.uint8)).save(tmp_path / "big.png")
    Image.fromarray(np.zeros((1024, 500, 3), np.uint8)).save(tmp_path / "narrow.png")
    assert g1.source_image(tmp_path / "big.png").shape == (512, 512, 3)
    with pytest.raises(ValueError, match="enlarged"):
        g1.source_image(tmp_path / "narrow.png")


class _MeanRunner:
    """Probability = mean pixel of the view, so every outcome can be traced to its view."""

    def predict(self, batch):
        return SimpleNamespace(prob=batch.mean(dim=(1, 2, 3)).numpy())


class _Identity:
    def apply(self, raw):
        return raw

    def predict(self, raw):
        return (raw >= .5).astype(int)


def test_outcomes_line_up_with_their_views(tmp_path):
    from PIL import Image
    from activevision.data.mvtec import to_tensor
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 256, (600, 640, 3), dtype=np.uint8)).save(tmp_path / "s.png")
    source, restorers = g1.source_image(tmp_path / "s.png"), g1.Restorers()
    states = g1.state_views(source, "sha", restorers)
    assert [(a, s) for a, s, _, _ in states] == list(g1.CONDITIONS)
    raw = g1.state_probabilities(_MeanRunner(), states)
    for (axis, severity, views, features), probs in zip(states, raw):
        assert set(features) == set(g1.FEATURES) and set(probs) == set(g1.OUTCOME_KEYS)
        for r in g1.RESTORATIONS:
            for size in (g1.LOOK, g1.REINSPECT):
                assert views[size][r].shape == (size, size, 3)
                assert probs[f"{r}@{size}"] == pytest.approx(float(to_tensor(views[size][r]).mean()), abs=1e-6)
    table = g1.generate(_MeanRunner(), _Identity(), restorers,
                        [{"path": str(tmp_path / "s.png"), "source_sha256": "sha", "label": 1}], "Copper_Stator", "x")
    g1.validate_ledger(table)
    assert len(table) == len(g1.CONDITIONS)


def test_training_views_vary_by_epoch_and_validation_views_are_fixed(tmp_path):
    from PIL import Image
    rows = [{"category": "c", "source_sha256": f"s{i}", "label": i % 2} for i in range(22)]
    for row in rows:
        g1.cache_path(tmp_path, row).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((512, 512, 3), 100 + len(row["source_sha256"]), np.uint8)).save(g1.cache_path(tmp_path, row))
    train, val = g1.RobustViews(rows, tmp_path, True), g1.RobustViews(rows, tmp_path, False)
    first = [train.sample(i) for i in range(len(rows))]
    assert first == [train.sample(i) for i in range(len(rows))]
    train.set_epoch(1)
    assert first != [train.sample(i) for i in range(len(rows))]
    restorations = set()
    for epoch in range(5):
        train.set_epoch(epoch)
        restorations |= {train.sample(i)[2] for i in range(len(rows))}
    assert "none" in restorations and len(restorations) > 2
    assert [val.sample(i)[:3] for i in range(11)] == [(a, s, "none") for a, s in g1.CONDITIONS]
    train.set_resolution(g1.REINSPECT)
    item = train[0]
    assert tuple(item["image"].shape) == (3, g1.REINSPECT, g1.REINSPECT) and item["label"] == 0


def test_epoch_and_size_reach_persistent_workers(tmp_path):
    from PIL import Image
    from torch.utils.data import DataLoader
    rows = [{"category": "c", "source_sha256": f"s{i}", "label": 0} for i in range(2)]
    for row in rows:
        g1.cache_path(tmp_path, row).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((512, 512, 3), np.uint8)).save(g1.cache_path(tmp_path, row))
    data = g1.RobustViews(rows, tmp_path, True)
    loader = DataLoader(data, batch_size=2, num_workers=1, persistent_workers=True)
    assert next(iter(loader))["image"].shape[-1] == g1.LOOK
    data.set_resolution(g1.REINSPECT)
    assert next(iter(loader))["image"].shape[-1] == g1.REINSPECT


def _ledger(sources=120, seed=0, categories=g1.CATEGORIES, dark_helps=True):
    """Dark states: CLAHE fixes the 128 px look. Low confidence: re-inspection fixes it."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(sources):
        label, category = int(s % 3 == 0), categories[s % len(categories)]
        for axis, severity in g1.CONDITIONS:
            dark = axis == "lowlight" and severity > 0
            unsure = rng.uniform() < .3
            row = {"state_id": f"{s}:{axis}:{severity}", "source_sha256": f"src{s}", "category": category,
                   "label": label, "axis": axis, "severity": severity,
                   "luma_mean": rng.uniform(.02, .08) if dark else rng.uniform(.3, .7), "luma_std": rng.uniform(),
                   "log_laplacian_var": rng.normal(), "noise_mad": rng.uniform(), "blockiness": rng.uniform(.9, 1.1)}
            for r in g1.RESTORATIONS:
                fixed = dark and dark_helps and r == "classical:clahe"
                first = 1 if fixed else (0 if dark or unsure else 1)
                if r not in ("none", "classical:clahe") and rng.uniform() < .2:
                    first = 0
                second = 1 if unsure and not dark else first
                for size, correct in ((g1.LOOK, first), (g1.REINSPECT, second)):
                    conf = rng.uniform(.5, .65) if (unsure and size == g1.LOOK) else rng.uniform(.8, 1.)
                    row.update({f"{r}@{size}|prob": float(correct == label), f"{r}@{size}|pred": int(correct == label) * label,
                                f"{r}@{size}|correct": correct, f"{r}@{size}|conf": conf})
            rows.append(row)
    return pd.DataFrame(rows)


def test_ledger_validation_catches_missing_states():
    w = _ledger(sources=7)
    g1.validate_ledger(w)
    with pytest.raises(ValueError, match="states"):
        g1.validate_ledger(w.iloc[1:])


def test_policy_restores_dark_states_and_reinspects_unsure_ones():
    w = _ledger()
    policy = g1.Policy.fit(w, COSTS, 1.)
    applied = policy.apply(w, COSTS)
    dark = ((w.axis == "lowlight") & (w.severity > 0)).to_numpy()
    assert (applied.restoration[dark] == "classical:clahe").mean() > .9
    assert (applied.restoration[~dark] != "none").mean() < .3
    assert .6 <= policy.tau <= .9 and applied.reinspect.mean() > .1
    cascade = g1.Policy.fit(w, COSTS, 0., restore=False).apply(w, COSTS)
    assert (cascade.restoration == "none").all()
    metrics = g1.evaluate(w, applied, cascade, COSTS, 1 / 3)
    assert metrics["gain_over_cascade"] > .05 and metrics["restoration_useful"]
    assert metrics["sequential_oracle_gain"] >= 0
    assert (g1.oracle_utility(w, COSTS) >= applied.utility.to_numpy() - 1e-12).all()


def test_policy_never_reads_category_or_severity():
    w = _ledger()
    policy = g1.Policy.fit(w, COSTS, 1.)
    scrambled = w.assign(category="z", axis="clean", severity=0)
    left, right = policy.apply(w, COSTS), policy.apply(scrambled, COSTS)
    assert (left.restoration == right.restoration).all() and (left.utility == right.utility).all()


def test_each_step_pays_its_own_price():
    w = _ledger(sources=7)
    always = g1.Policy(None, 1.01, 0.).apply(w, COSTS)
    assert np.allclose(always.cost, COSTS["reinspect_pass"])
    assert np.allclose(always.utility, always.final_correct - always.stop_correct - .05 * COSTS["reinspect_pass"])
    never = g1.Policy(None, 0., 0.).apply(w, COSTS)
    assert (never.utility == 0).all() and (never.harm == 0).all()
    restored = np.array(["classical:default", "none"], dtype=object)
    assert np.allclose(g1.first_cost(COSTS, restored), [.19, 0.])
    assert np.allclose(g1.reinspect_cost(COSTS, restored), [1.12 + .69, 1.12])


def test_penalty_choice_qualifies_on_a_helpful_ledger_and_refuses_a_useless_one():
    chosen, records = g1.choose_penalty(_ledger(sources=210), COSTS, 1 / 3, lambdas=(0., 1.))
    assert chosen is not None and all(len(r["loco_gain_over_stop"]) == 7 for r in records)
    assert records[[r["lambda"] for r in records].index(chosen)]["deployment_feasibility"]["passed"]
    chosen, records = g1.choose_penalty(_ledger(sources=140, dark_helps=False), COSTS, 1 / 3, lambdas=(0., 1.))
    assert chosen is None and not any(r["qualifies"] for r in records)


def _applied(sources, error_rate, seed=0):
    rng = np.random.default_rng(seed)
    n = sources * 5
    return pd.DataFrame({"source_sha256": np.repeat([f"s{i}" for i in range(sources)], 5),
                         "final_correct": (rng.uniform(size=n) >= error_rate).astype(int),
                         "final_conf": rng.uniform(.5, 1., n)})


def test_deployment_feasibility_needs_both_halves():
    assert g1.deployment_feasibility(_applied(400, 0.))["passed"]
    failed = g1.deployment_feasibility(_applied(400, .3))
    assert not failed["passed"] and len(failed["halves"]) == 2
    halves = _applied(400, 0.).source_sha256.map(lambda s: int(g1.rank(s)[0], 16) < 8)
    assert .4 < halves.mean() < .6


def test_review_threshold_needs_support_and_coverage():
    assert g1.review_status(None) == "CALIBRATION_NO_GO"
    assert g1.review_status(SimpleNamespace(coverage=.54)) == "CALIBRATION_NO_GO"
    assert g1.review_status(SimpleNamespace(coverage=.55)) == "CALIBRATION_PASS"


def _metrics(**overrides):
    base = {"mean_stop_correct": .7, "gain_over_stop": .05, "cascade_gain_over_stop": .03, "harmful_action_rate": .03,
            "restoration_harm_reduction": .5, "restoration_rate": .2, "min_restorations_per_category": 10,
            "sequential_oracle_gain": .1, "sources": 1050, "restoration_useful": True}
    return {**base, **overrides}


RULES = GoNoGoRules(min_gain_over_stop=.01, min_gain_over_cascade=.005, max_harmful_action_rate=.10,
                    min_restoration_harm_reduction=.25, min_restoration_state_coverage=.03,
                    min_restoration_states_per_category_profile=3, min_sequential_oracle_gain=.02,
                    max_test_selective_risk=.10, min_test_coverage=.50, require_all_category_folds=True)
FOLDS = {c: .02 for c in g1.CATEGORIES}
RISK = {"supported": True, "evaluation_selective_risk": .08, "evaluation_coverage": .6}


def test_verdict_passes_only_when_every_check_passes():
    passed = g1.verdict(_metrics(), FOLDS, RISK, RULES)
    assert passed["status"] == "CAD3_G1_RESEARCH_AND_DEPLOYMENT_GO" and passed["restoration_claim_authorized"]
    assert len(passed["checks"]) == 11 and all(c["passed"] for c in passed["checks"])
    blocked = g1.verdict(_metrics(), FOLDS, {**RISK, "evaluation_coverage": .4}, RULES)
    assert blocked["status"] == "CAD3_G1_RESEARCH_GO_DEPLOYMENT_BLOCKED" and blocked["research_authorized"]
    risky = g1.verdict(_metrics(), FOLDS, {**RISK, "evaluation_selective_risk": .11}, RULES)
    assert risky["status"] == "CAD3_G1_RESEARCH_GO_DEPLOYMENT_BLOCKED"
    one_fold = g1.verdict(_metrics(), {**FOLDS, "Copper_Stator": .009}, RISK, RULES)
    assert one_fold["status"] == "CAD3_G1_RESEARCH_NO_GO"
    assert g1.verdict(_metrics(sources=249), FOLDS, RISK, RULES)["status"] == "CAD3_G1_RESEARCH_NO_GO"


def test_a_policy_that_never_restores_cannot_pass_research():
    result = g1.verdict(_metrics(restoration_rate=0., min_restorations_per_category=0, restoration_harm_reduction=0.,
                                 restoration_useful=False), FOLDS, RISK, RULES)
    assert not result["research_authorized"] and not result["restoration_claim_authorized"]


def test_unsupported_review_threshold_blocks_deployment_only():
    result = g1.verdict(_metrics(), FOLDS, {"supported": False}, RULES)
    assert result["research_authorized"] and not result["deployment_authorized"]


def test_bootstrap_brackets_the_point_estimate():
    w = _ledger(sources=60)
    applied = g1.Policy.fit(w, COSTS, 1.).apply(w, COSTS)
    cascade = g1.Policy.fit(w, COSTS, 0., restore=False).apply(w, COSTS)
    interval = g1.bootstrap(applied, cascade, draws=300)
    assert interval["gain_over_stop"][0] <= applied.utility.mean() <= interval["gain_over_stop"][1]


SMALL = {"holdout": (2, 1), "calibration": (2, 1), "development": (2, 1)}


def _tree(root):
    from PIL import Image
    rng = np.random.default_rng(0)
    for category in g1.DATASET_CATEGORIES:
        for folder, count in (("train/good", 9), ("test/good", 2), ("test/dent", 7)):
            (root / category / folder).mkdir(parents=True, exist_ok=True)
            for i in range(count):
                Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(root / category / folder / f"{i:03d}.png")
        (root / category / "ground_truth" / "dent").mkdir(parents=True)
        Image.fromarray(np.zeros((32, 32), np.uint8)).save(root / category / "ground_truth" / "dent" / "000_mask.png")
    Image.fromarray(rng.integers(0, 256, (32, 40, 3), dtype=np.uint8)).save(root / "Aluminum_Pc" / "train" / "good" / "wide.png")
    shutil.copy(root / "Copper_Stator" / "train" / "good" / "000.png", root / "Iron_Stator" / "test" / "dent" / "copy.png")


@pytest.fixture
def small(monkeypatch, tmp_path):
    monkeypatch.setattr(g1, "COUNTS", SMALL)
    monkeypatch.setattr(g1, "SIZES", {c: (32, 32) for c in g1.CATEGORIES})
    monkeypatch.setattr(g1, "CACHE_WORKERS", 1)
    _tree(tmp_path / "data")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "costs.json").write_text('{"reinspect_pass": 1.12}')
    return tmp_path


def test_prepare_freezes_a_disjoint_plan_and_hides_holdout_labels(small):
    plan = g1.prepare(small / "data", small / "out")
    assert len(plan["reserved_confirmation_hashes"]) == 7 * 3
    assert plan["holdout_counts"] == {"normal": 14, "anomalous": 7} and plan["holdout_mix"] == pytest.approx(1 / 3)
    assert plan["excluded"]["by_reason"] == {"category_not_used": 18, "duplicate_content": 2, "other_size": 1}
    verified = g1.verify(small / "out" / "plan.json")
    assert set(verified["categories"]) == set(g1.CATEGORIES)
    pools = verified["categories"]["Copper_Stator"]
    assert {k: len(v) for k, v in pools.items()} == {"calibration": 3, "development": 3, "train": 2 + 2, "val": 2 + 2}
    assert "label" not in pd.read_csv(small / "out" / "holdout" / "manifest.csv").columns
    with pytest.raises(FileExistsError):
        g1.prepare(small / "data", small / "out")


def test_costs_come_before_the_plan(small):
    (small / "out" / "costs.json").unlink()
    with pytest.raises(ValueError, match="costs first"):
        g1.prepare(small / "data", small / "out")
    (small / "out" / "costs.json").write_text("{}")
    g1.prepare(small / "data", small / "out")
    with pytest.raises(ValueError, match="before prepare"):
        g1.costs(small / "out")


def test_changed_holdout_or_costs_are_refused(small):
    g1.prepare(small / "data", small / "out")
    labels = small / "out" / "holdout" / "labels.csv"
    original = labels.read_text()
    labels.write_text(original + "x,1,dent\n")
    with pytest.raises(ValueError, match="changed"):
        g1.verify(small / "out" / "plan.json")
    labels.write_text(original)
    g1.verify(small / "out" / "plan.json")
    (small / "out" / "costs.json").write_text('{"reinspect_pass": 0.5}')
    with pytest.raises(ValueError, match="costs changed"):
        g1.verify(small / "out" / "plan.json")


def test_gpu_stages_require_authorization(tmp_path):
    with pytest.raises(ValueError, match="authorize-training"):
        g1.run(tmp_path / "plan.json", False)
    with pytest.raises(ValueError, match="authorize-confirmation"):
        g1.confirm(tmp_path / "seal.json", tmp_path / "out", authorize=False)


def _fake_rows(sources, category, split, seed):
    """Synthetic outcome rows for the given sources, in the ledger's layout."""
    w = _ledger(sources=len(sources), seed=seed, categories=(category,))
    ids = {f"src{i}": s["source_sha256"] for i, s in enumerate(sources)}
    labels = {s["source_sha256"]: int(s["label"]) for s in sources}
    w["source_sha256"] = w.source_sha256.map(ids)
    w["state_id"] = w.source_sha256 + ":" + w.axis + ":" + w.severity.astype(str)
    return w.assign(label=w.source_sha256.map(labels), split=split)


def test_fit_calibrate_seal_and_confirm_run_end_to_end(small, monkeypatch):
    import json
    from activevision.artifacts import atomic_write_csv, sha256_file
    out, policy_dir = small / "out", small / "policy"
    (out / "costs.json").write_text(json.dumps(COSTS))
    g1.prepare(small / "data", out)
    plan_path = out / "plan.json"
    development = _ledger(sources=210).assign(source_sha256=lambda f: "dev" + f.source_sha256,
                                              state_id=lambda f: "dev" + f.state_id)
    atomic_write_csv(out / "development_ledger.csv", development)
    (out / "status.json").write_text(json.dumps({"status": "G1_DEVELOPMENT_READY",
                                                 "ledger_sha256": sha256_file(out / "development_ledger.csv")}))
    choose = g1.choose_penalty
    monkeypatch.setattr(g1, "choose_penalty", lambda w, c, m: choose(w, c, m, lambdas=(0.,)))
    fitted = g1.fit(plan_path, policy_dir)
    assert fitted["status"] == "DEVELOPMENT_POLICY_CHOSEN" and fitted["lambda"] == 0.
    with pytest.raises(FileExistsError):
        g1.fit(plan_path, policy_dir)

    monkeypatch.setattr(g1, "_runtime", lambda p: (g1.verify(p), SimpleNamespace(device="cpu")))
    (out / "runner_contract.json").write_text(json.dumps(g1._contract(plan_path)))

    def fake_split(directory, plan, plan_hash, config, split, sources_for, allow_training):
        assert split == "calibration" and not allow_training
        w = _ledger(sources=150, seed=1).assign(source_sha256=lambda f: "cal" + f.source_sha256,
                                                 state_id=lambda f: "cal" + f.state_id)
        atomic_write_csv(directory / f"{split}_ledger.csv", w)
        return w
    monkeypatch.setattr(g1, "_generate_split", fake_split)
    review = g1.calibrate(plan_path, policy_dir)
    assert review["status"] == "CALIBRATION_PASS" and review["threshold"]["coverage"] >= .55

    for category in g1.CATEGORIES:
        g1.checkpoint_path(out, category).write_bytes(category.encode())
    sealed = g1.seal(plan_path, policy_dir, small / "seal.json")
    assert sealed["lambda"] == 0. and len(sealed["source_hashes"]) == 21 and not sealed["deployment_authorized"]

    monkeypatch.setattr(g1, "load_classifier", lambda *args: (None, None))
    monkeypatch.setattr(g1, "generate", lambda runner, cal, restorers, sources, category, split:
                        _fake_rows(sources, category, split, seed=2))
    result = g1.confirm(small / "seal.json", small / "confirmation", small / "registry", authorize=True)
    assert result["status"] in ("CAD3_G1_RESEARCH_AND_DEPLOYMENT_GO", "CAD3_G1_RESEARCH_GO_DEPLOYMENT_BLOCKED",
                                "CAD3_G1_RESEARCH_NO_GO")
    assert result["metrics"]["sources"] == 21 and set(result["category_folds"]) == set(g1.CATEGORIES)
    assert len(result["checks"]) == 11 and result["risk"]["supported"]
    assert json.loads((small / "confirmation" / "result.json").read_text())["seal_sha256"] == sha256_file(small / "seal.json")
    with pytest.raises(FileExistsError):
        g1.confirm(small / "seal.json", small / "confirmation", small / "registry", authorize=True)


def test_seal_refuses_a_failed_calibration(small, monkeypatch, tmp_path):
    import json
    policy_dir = tmp_path / "policy"
    policy_dir.mkdir()
    monkeypatch.setattr(g1, "load_policy", lambda d: ({}, None))
    g1.prepare(small / "data", small / "out")
    (policy_dir / "review.json").write_text(json.dumps({"status": "CALIBRATION_NO_GO"}))
    with pytest.raises(ValueError, match="hold-out stays unread"):
        g1.seal(small / "out" / "plan.json", policy_dir, tmp_path / "seal.json")
