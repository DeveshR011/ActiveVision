"""m1 freezes its pools by rank, never sees category or severity, and cannot pass vacuously."""

import numpy as np
import pandas as pd
import pytest

from activevision.decision.protocol import GoNoGoRules
from activevision.experiments import mpdd_m1 as m1

TIER = 0.1568


def _sources(normals=100, anomalies=40, category="c"):
    return ([{"source_sha256": f"{category}n{i}", "label": 0, "synthetic": False, "path": f"n{i}"} for i in range(normals)]
            + [{"source_sha256": f"{category}a{i}", "label": 1, "synthetic": False, "path": f"a{i}"} for i in range(anomalies)])


def test_pools_follow_the_preregistered_shares_and_ranks():
    rows = _sources()
    split = m1.split_category(rows)
    count = {p: (sum(r["label"] == 0 for r in v), sum(r["label"] == 1 for r in v)) for p, v in split.items()}
    assert count["holdout"] == (20, 12) and count["calibration"] == (10, 6) and count["development"] == (20, 10)
    held = sorted((r for r in rows if r["label"] == 1), key=lambda r: m1.rank(r["source_sha256"]))[:12]
    assert {r["source_sha256"] for r in split["holdout"] if r["label"]} == {r["source_sha256"] for r in held}
    every = [r["source_sha256"] for v in split.values() for r in v]
    assert len(every) == len(set(every)) == len(rows)
    assert m1.split_category(rows) == split


def test_share_count_rounds_half_up():
    assert m1.share_count(.15, 30) == 5 and m1.share_count(.3, 14) == 4 and m1.share_count(.2, 158) == 32


def test_too_few_classifier_sources_is_refused():
    with pytest.raises(ValueError, match="too few"):
        m1.split_category(_sources(normals=100, anomalies=4))


def _ledger(sources=120, seed=0, categories=("a", "b", "c", "d", "e", "f"), dark_helps=True):
    """Dark states: CLAHE fixes the 64 px look. Low confidence: re-inspection fixes it."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(sources):
        label, category = int(s % 3 == 0), categories[s % len(categories)]
        for axis, severity in m1.CONDITIONS:
            dark = axis == "lowlight" and severity > 0
            unsure = rng.uniform() < .3
            row = {"state_id": f"{s}:{axis}:{severity}", "source_sha256": f"src{s}", "category": category,
                   "label": label, "axis": axis, "severity": severity,
                   "luma_mean": rng.uniform(.02, .08) if dark else rng.uniform(.3, .7), "luma_std": rng.uniform(),
                   "log_laplacian_var": rng.normal(), "noise_mad": rng.uniform(), "blockiness": rng.uniform(.9, 1.1)}
            for r in m1.RESTORATIONS:
                fixed = dark and dark_helps and r == "classical:clahe"
                first = 1 if fixed else (0 if dark or unsure else 1)
                if r not in ("none", "classical:clahe") and rng.uniform() < .2:
                    first = 0
                second = 1 if unsure and not dark else first
                for size, correct in ((m1.LOOK, first), (m1.REINSPECT, second)):
                    conf = rng.uniform(.5, .65) if (unsure and size == m1.LOOK) else rng.uniform(.8, 1.)
                    row.update({f"{r}@{size}|prob": float(correct == label), f"{r}@{size}|pred": int(correct == label) * label,
                                f"{r}@{size}|correct": correct, f"{r}@{size}|conf": conf})
            rows.append(row)
    return pd.DataFrame(rows)


def test_ledger_validation_catches_missing_states():
    w = _ledger(sources=6)
    m1.validate_ledger(w)
    with pytest.raises(ValueError, match="states"):
        m1.validate_ledger(w.iloc[1:])


def test_policy_restores_dark_states_and_reinspects_unsure_ones():
    w = _ledger()
    policy = m1.Policy.fit(w, TIER, 1.)
    applied = policy.apply(w, TIER)
    dark = (w.axis == "lowlight") & (w.severity > 0)
    assert (applied.restoration[dark.to_numpy()] == "classical:clahe").mean() > .9
    # Boosting overshoots slightly above zero on some noise states, as in r1; most stay unrestored.
    assert (applied.restoration[~dark.to_numpy()] != "none").mean() < .3
    assert .6 <= policy.tau <= .99 and applied.reinspect.mean() > .1
    cascade = m1.Policy.fit(w, TIER, 0., restore=False).apply(w, TIER)
    assert (cascade.restoration == "none").all()
    metrics = m1.evaluate(w, applied, cascade, TIER, .283)
    assert metrics["gain_over_cascade"] > .05 and metrics["restoration_useful"]
    assert metrics["sequential_oracle_gain"] >= 0


def test_policy_never_reads_category_or_severity():
    w = _ledger()
    policy = m1.Policy.fit(w, TIER, 1.)
    scrambled = w.assign(category="z", axis="clean", severity=0)
    left, right = policy.apply(w, TIER), policy.apply(scrambled, TIER)
    assert (left.restoration == right.restoration).all() and (left.utility == right.utility).all()


def test_costs_are_charged_once_per_step():
    w = _ledger(sources=6)
    always = m1.Policy(None, 1.01, 0.).apply(w, TIER)
    assert np.allclose(always.cost, m1.REINSPECT_COST)
    expected = always.final_correct - always.stop_correct - .05 * m1.REINSPECT_COST
    assert np.allclose(always.utility, expected)
    never = m1.Policy(None, 0., 0.).apply(w, TIER)
    assert (never.utility == 0).all() and (never.harm == 0).all()


def test_penalty_choice_qualifies_on_a_helpful_ledger_and_refuses_a_useless_one():
    chosen, records = m1.choose_penalty(_ledger(sources=180), TIER, .283, lambdas=(0., 1.))
    assert chosen is not None and all(len(r["loco_gain_over_stop"]) == 6 for r in records)
    chosen, records = m1.choose_penalty(_ledger(sources=120, dark_helps=False), TIER, .283, lambdas=(0., 1.))
    assert chosen is None and not any(r["qualifies"] for r in records)


def _metrics(**overrides):
    base = {"mean_stop_correct": .7, "gain_over_stop": .05, "cascade_gain_over_stop": .03, "harmful_action_rate": .03,
            "restoration_harm_reduction": .5, "restoration_rate": .2, "min_restorations_per_category": 10,
            "sequential_oracle_gain": .1, "sources": 297, "restoration_useful": True}
    return {**base, **overrides}


RULES = GoNoGoRules(min_gain_over_stop=.01, min_gain_over_cascade=.005, max_harmful_action_rate=.10,
                    min_restoration_harm_reduction=.25, min_restoration_state_coverage=.03,
                    min_restoration_states_per_category_profile=3, min_sequential_oracle_gain=.02,
                    max_test_selective_risk=.10, min_test_coverage=.50, require_all_category_folds=True)
FOLDS = {c: .02 for c in m1.CATEGORIES}
RISK = {"supported": True, "evaluation_selective_risk": .08, "evaluation_coverage": .6}


def test_verdict_passes_only_when_every_check_passes():
    assert m1.verdict(_metrics(), FOLDS, RISK, RULES)["status"] == "MPDD_M1_RESEARCH_AND_DEPLOYMENT_GO"
    blocked = m1.verdict(_metrics(), FOLDS, {**RISK, "evaluation_coverage": .4}, RULES)
    assert blocked["status"] == "MPDD_M1_RESEARCH_GO_DEPLOYMENT_BLOCKED" and blocked["research_authorized"]
    one_fold = m1.verdict(_metrics(), {**FOLDS, "connector": .009}, RISK, RULES)
    assert one_fold["status"] == "MPDD_M1_RESEARCH_NO_GO"
    assert m1.verdict(_metrics(sources=249), FOLDS, RISK, RULES)["status"] == "MPDD_M1_RESEARCH_NO_GO"


def test_a_policy_that_never_restores_cannot_pass_research():
    result = m1.verdict(_metrics(restoration_rate=0., min_restorations_per_category=0, restoration_harm_reduction=0.,
                                 restoration_useful=False), FOLDS, RISK, RULES)
    assert not result["research_authorized"] and not result["restoration_claim_authorized"]


def test_unsupported_review_threshold_blocks_deployment_only():
    result = m1.verdict(_metrics(), FOLDS, {"supported": False}, RULES)
    assert result["research_authorized"] and not result["deployment_authorized"]


def test_bootstrap_brackets_the_point_estimate():
    w = _ledger(sources=60)
    applied = m1.Policy.fit(w, TIER, 1.).apply(w, TIER)
    cascade = m1.Policy.fit(w, TIER, 0., restore=False).apply(w, TIER)
    interval = m1.bootstrap(applied, cascade, draws=300)
    assert interval["gain_over_stop"][0] <= applied.utility.mean() <= interval["gain_over_stop"][1]


def _tree(root, normals=20, anomalies=14):
    from PIL import Image
    rng = np.random.default_rng(0)
    for category in m1.CATEGORIES:
        for folder, count in (("train/good", normals - 5), ("test/good", 5), ("test/dent", anomalies)):
            (root / category / folder).mkdir(parents=True, exist_ok=True)
            for i in range(count):
                Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(root / category / folder / f"{i:03d}.png")
        (root / category / "ground_truth" / "dent").mkdir(parents=True)
        Image.fromarray(np.zeros((8, 8), np.uint8)).save(root / category / "ground_truth" / "dent" / "000_mask.png")


def test_prepare_freezes_a_disjoint_plan_and_hides_holdout_labels(tmp_path):
    _tree(tmp_path / "data")
    plan = m1.prepare(tmp_path / "data", tmp_path / "out")
    assert len(plan["reserved_confirmation_hashes"]) == 6 * (4 + 4)
    assert plan["holdout_counts"] == {"normal": 24, "anomalous": 24} and plan["holdout_mix"] == .5
    verified = m1.verify(tmp_path / "out" / "plan.json")
    pools = verified["categories"]["connector"]
    assert {k: len(v) for k, v in pools.items()} == {"calibration": 2 + 2, "development": 4 + 4, "train": 8 + 2, "val": 2 + 2}
    first = [r for r in pools["development"] if r["label"] == 1][0]
    assert first["mask_path"] is None or first["mask_path"].endswith("_mask.png")
    for rows in pools.values():
        assert all("source_sha256" in r and "label" in r for r in rows)
    assert "label" not in pd.read_csv(tmp_path / "out" / "holdout" / "manifest.csv").columns
    with pytest.raises(FileExistsError):
        m1.prepare(tmp_path / "data", tmp_path / "out")


def test_a_changed_holdout_file_is_refused(tmp_path):
    _tree(tmp_path / "data")
    m1.prepare(tmp_path / "data", tmp_path / "out")
    labels = tmp_path / "out" / "holdout" / "labels.csv"
    labels.write_text(labels.read_text() + "x,1,dent\n")
    with pytest.raises(ValueError, match="changed"):
        m1.verify(tmp_path / "out" / "plan.json")


def test_gpu_stages_require_authorization(tmp_path):
    with pytest.raises(ValueError, match="authorize-training"):
        m1.run(tmp_path / "plan.json", False)
    with pytest.raises(ValueError, match="authorize-confirmation"):
        m1.confirm(tmp_path / "seal.json", tmp_path / "out", authorize=False)
