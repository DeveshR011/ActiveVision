"""g3 scores recalibrated clean looks under a recognised condition, prices every step, and cannot pass vacuously."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate

AXES = tuple(sorted({axis for axis, _ in g1.CONDITIONS}))
R128 = {"classical:clahe": .06, "classical:unsharp": .05, "classical:bilateral": .08, "classical:default": .19}
R512 = {"classical:clahe": .9, "classical:unsharp": .7, "classical:bilateral": 1.2, "classical:default": 2.8}
COSTS = {"restoration": {**{f"{r}@{g3.LOOK}": p for r, p in R128.items()},
                         **{f"{r}@{g3.SECOND}": p for r, p in R512.items()},
                         f"{g3.LEARNED}@{g3.LOOK}": .5, f"{g3.LEARNED}@{g3.SECOND}": .5},
         "second_pass": 1.0, "gate": .1}


# --- gate statistics and the recogniser -------------------------------------------------

def _reference_statistics(view):
    """A slow float64 reimplementation: OpenCV's default border is reflect-101, numpy's "reflect"."""
    import cv2
    gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY).astype(np.float64)
    h, w = gray.shape
    cdf = np.array([(gray <= v).mean() for v in range(256)])
    p01, p50, p99 = (float(np.argmax(cdf >= q)) for q in (.01, .5, .99))
    mean, std = gray.mean(), gray.std()
    k = gate.IMMERKAER.astype(np.float64)
    inner = sum(k[i, j] * gray[i:h - 2 + i, j:w - 2 + j] for i in range(3) for j in range(3))
    noise = np.sqrt(np.pi / 2) * np.abs(inner).sum() / (6 * (w - 2) * (h - 2))
    padded = np.pad(gray, 1, mode="reflect")

    def correlate(kernel):
        kernel = np.asarray(kernel, dtype=np.float64)
        return sum(kernel[i, j] * padded[i:i + h, j:j + w] for i in range(3) for j in range(3))
    sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sharp = (np.abs(correlate(sobel)).sum() + np.abs(correlate(sobel.T)).sum()) / (h * w)
    lap = correlate([[0, 1, 0], [1, -4, 1], [0, 1, 0]]).var()
    return {"v2_noise": noise, "v2_noise_rel": noise / (mean + 1), "v2_p01": p01, "v2_p50": p50, "v2_p99": p99,
            "v2_sharp_rel": sharp / (std + 1), "v2_lap_rel": np.log((lap + 1e-3) / (std ** 2 + 1)),
            "v2_dark_frac": cdf[20]}


def _views():
    rng = np.random.default_rng(3)
    ramp = np.tile(np.linspace(0, 255, 128, dtype=np.uint8)[None, :, None], (128, 1, 3))
    dark = (rng.integers(0, 40, (128, 128, 3))).astype(np.uint8)
    return [rng.integers(0, 256, (128, 128, 3), dtype=np.uint8), ramp, dark]


@pytest.mark.parametrize("index", range(3))
def test_statistics_match_a_reference_implementation(index):
    view = _views()[index]
    got, expected = gate.statistics(view), _reference_statistics(view)
    assert tuple(got) == gate.STATISTICS
    for name in gate.STATISTICS:
        assert got[name] == pytest.approx(expected[name], rel=1e-4, abs=1e-4), name


def _axis_table(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    axis = rng.choice(AXES, n)
    x = rng.normal(size=(n, len(gate.STATISTICS))) + np.array([AXES.index(a) for a in axis])[:, None] * .4
    return pd.DataFrame(x, columns=list(gate.STATISTICS)).assign(axis=axis)


def test_vectorised_recogniser_decides_as_sklearn():
    from sklearn.ensemble import HistGradientBoostingClassifier
    table = _axis_table()
    model = HistGradientBoostingClassifier(max_iter=40, max_depth=6, random_state=0).fit(gate.matrix(table), table.axis)
    fast = gate.FastRecogniser(model)
    probe = _axis_table(400, seed=1)
    x = gate.matrix(probe)
    assert [fast.predict_one(row) for row in x] == list(model.predict(x))
    assert np.allclose([fast.raw(row) for row in x[:20]], model._raw_predict(x[:20]))
    with pytest.raises(ValueError, match="finite"):
        fast.predict_one(np.full(len(gate.STATISTICS), np.nan))
    with pytest.raises(ValueError, match="finite"):
        fast.predict_one(x[0][:-1])
    binary = HistGradientBoostingClassifier(max_iter=5).fit(x, (probe.axis == "clean").to_numpy())
    with pytest.raises(ValueError, match="multiclass"):
        gate.FastRecogniser(binary)


def test_recogniser_is_trained_deterministically_and_checked_against_sklearn():
    table = _axis_table(600)
    a, b = gate.train_recogniser(table), gate.train_recogniser(table)
    x = gate.matrix(_axis_table(200, seed=2))
    assert (a.predict(x) == b.predict(x)).all() and a.get_params()["max_depth"] == 6
    g3.check_recogniser(a, pd.DataFrame(x, columns=list(gate.STATISTICS)))
    with pytest.raises(ValueError, match="statistics"):
        gate.train_recogniser(table.drop(columns="v2_noise"))


# --- ledgers and recalibration -----------------------------------------------------

def _ledger(split="development", per_category=8, seed=0, categories=g3.CATEGORIES):
    """Ledger rows; the recognisable axis is written into v2_p50 so a key model can read it back."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in categories:
        for i in range(per_category):
            sha = f"{c}-{split}-{i}"
            label = int(i % 3 == 0)
            for axis, severity in g1.CONDITIONS:
                row = {"state_id": g1.state_id(sha, axis, severity), "source_sha256": sha, "category": c,
                       "split": split, "axis": axis, "severity": severity, "label": label,
                       **{s: float(rng.uniform()) for s in gate.STATISTICS}}
                row["v2_p50"] = float(AXES.index(axis))
                for r in g3.RESTORATIONS:
                    for size in g3.SIZES:
                        row[f"{r}@{size}|clean"] = float(np.clip(.45 + .2 * label + rng.normal(0, .25), .01, .99))
                rows.append(row)
    return pd.DataFrame(rows, columns=g3.ledger_columns())


class _AxisModel:
    """Reads the axis back from v2_p50, like a perfect recogniser."""

    def predict(self, x):
        return np.array([AXES[int(v)] for v in np.asarray(x)[:, gate.STATISTICS.index("v2_p50")]], dtype=object)


def test_validate_ledger_rejects_broken_ledgers():
    w = _ledger(per_category=2)
    g3.validate_ledger(w, "development")
    with pytest.raises(ValueError, match="not all calibration"):
        g3.validate_ledger(w, "calibration")
    with pytest.raises(ValueError, match="every source"):
        g3.validate_ledger(w.iloc[1:])
    with pytest.raises(ValueError, match="duplicate"):
        g3.validate_ledger(pd.concat([w, w.iloc[:1]]))
    broken = w.copy()
    broken.loc[3, f"{g3.LEARNED}@{g3.SECOND}|clean"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        g3.validate_ledger(broken)
    with pytest.raises(ValueError, match="misses"):
        g3.validate_ledger(w.drop(columns=[f"none@{g3.LOOK}|clean"]))
    infinite = w.copy()
    infinite.loc[0, "v2_noise"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        g3.validate_ledger(infinite)


def _weighted_accuracy(z, y, mix, c):
    weights = g3.mix_weights(y, mix)
    return float((weights * ((z >= c).astype(int) == y)).sum())


def test_shift_maximises_mix_weighted_accuracy_and_is_monotone():
    rng = np.random.default_rng(0)
    for trial in range(20):
        y = rng.integers(0, 2, 60)
        y[:2] = [0, 1]
        p = np.clip(.3 + .3 * y + rng.normal(0, .2, 60), .001, .999)
        z = g3.logit(p)
        c = g3.fit_shift(p, y, 1 / 3)
        candidates = np.concatenate([[z.min() - 1, z.max() + 1], np.sort(z)])
        best = max(_weighted_accuracy(z, y, 1 / 3, t) for t in candidates)
        assert _weighted_accuracy(z, y, 1 / 3, c) == pytest.approx(best)
        assert not np.isclose(z, c).any()  # midway between neighbours, never on a state
    assert g3.fit_shift(np.array([.2, .3, .9]), np.array([0, 0, 1]), .5) == pytest.approx(
        (g3.logit(.3) + g3.logit(.9)) / 2)
    assert g3.fit_shift(np.array([.6, .7, .8]), np.array([1, 1, 0]), .99) < g3.logit(.6)
    with pytest.raises(ValueError, match="both labels"):
        g3.fit_shift(np.array([.2, .4]), np.array([1, 1]), .5)


def test_recalibration_is_per_category_size_and_restoration_and_reaches_stop():
    validation = _ledger("validation", per_category=6, seed=1)
    maps = g3.recalibration_maps(validation, 1 / 3)
    assert set(maps) == set(g3.CATEGORIES)
    assert all(set(m) == {f"{r}@{s}" for r in g3.RESTORATIONS for s in g3.SIZES} for m in maps.values())
    c = g3.CATEGORIES[2]
    part = validation[validation.category == c]
    key = f"none@{g3.LOOK}"
    assert maps[c][key] == g3.fit_shift(part[f"{key}|clean"].to_numpy(), part.label.to_numpy(), 1 / 3)
    w = g3.recalibrated(_ledger(seed=2), maps)
    z = g3.logit(w[f"{key}|clean"])
    shift = w.category.map({k: v[key] for k, v in maps.items()}).to_numpy()
    assert ((w[f"{key}|pred"] == 1) == (z >= shift)).all()
    assert (w[f"{key}|correct"] == (w[f"{key}|pred"] == w.label)).all()
    assert np.allclose(w[f"{key}|conf"], np.maximum(w[f"{key}|prob"], 1 - w[f"{key}|prob"]))
    for cat in g3.CATEGORIES:  # monotone within each category and look
        rows = w[w.category == cat].sort_values(f"{key}|clean")
        assert (np.diff(rows[f"{key}|prob"].to_numpy()) >= -1e-12).all()
    with pytest.raises(ValueError, match="no recalibration"):
        g3.recalibrated(_ledger(seed=2), {k: v for k, v in maps.items() if k != c})


def test_pick_refuses_unknown_restorations():
    w = g3.recalibrated(_ledger(per_category=1), {c: {f"{r}@{s}": 0. for r in g3.RESTORATIONS for s in g3.SIZES}
                                                  for c in g3.CATEGORIES})
    with pytest.raises(ValueError, match="unknown"):
        g3.pick(w, np.full(len(w), "esrgan", dtype=object), g3.LOOK, "correct")


# --- outcomes and policy ----------------------------------------------------------------

def _frame(categories=("a",), n=4, conf=.99):
    """States where every look is correct with confidence ``conf``; tests edit what they need."""
    rows = []
    for c in categories:
        for i in range(n):
            row = {"state_id": f"{c}:{i}", "source_sha256": f"{c}{i}", "category": c, "label": 0, "axis": "blur",
                   **{s: 0. for s in gate.STATISTICS}}
            for r in g3.RESTORATIONS:
                for size in g3.SIZES:
                    row[f"{r}@{size}|correct"], row[f"{r}@{size}|conf"] = 1, conf
            rows.append(row)
    return pd.DataFrame(rows)


def test_costs_are_paid_as_incurred_and_the_learned_restorer_once():
    w = _frame(conf=.6)
    first, sc, gp = COSTS["restoration"], COSTS["second_pass"], .1

    def cost(r, mode, tau):
        return float(g3.outcomes(w, r, mode, tau, COSTS, gate_price=gp).cost.iloc[0])
    assert cost("none", "none", .5) == pytest.approx(gp)
    assert cost("classical:clahe", "none", .5) == pytest.approx(gp + first[f"classical:clahe@{g3.LOOK}"])
    assert cost("classical:clahe", "none", .7) == pytest.approx(gp + first[f"classical:clahe@{g3.LOOK}"] + sc)
    assert cost("classical:clahe", "same", .7) == pytest.approx(
        gp + first[f"classical:clahe@{g3.LOOK}"] + sc + first[f"classical:clahe@{g3.SECOND}"])
    assert cost(g3.LEARNED, "same", .7) == pytest.approx(gp + .5 + sc)  # one restoration serves both looks
    assert cost(g3.LEARNED, "none", .7) == pytest.approx(gp + .5 + sc)
    applied = g3.outcomes(w, "classical:clahe", "same", .7, COSTS, gate_price=gp)
    assert np.allclose(applied.utility, applied.final_correct - applied.stop_correct - g3.COST_WEIGHT * applied.cost)
    assert g3.outcomes(w.assign(**{f"none@{g3.LOOK}|conf": .5}), "none", "none", .5, COSTS).reinspect.sum() == 0


def test_second_look_mode_picks_the_restored_or_unrestored_capture():
    w = _frame(n=1, conf=.6)
    w[f"classical:clahe@{g3.SECOND}|correct"] = 0
    assert g3.outcomes(w, "classical:clahe", "same", .7, COSTS).final_correct.iloc[0] == 0
    assert g3.outcomes(w, "classical:clahe", "none", .7, COSTS).final_correct.iloc[0] == 1
    assert g3.outcomes(w, "classical:clahe", "same", .5, COSTS).final_correct.iloc[0] == 1  # no second look


def test_trimmed_mean_drops_only_the_highest_category():
    assert g3.trimmed_mean([.1, .5, -.2]) == pytest.approx(-.05)
    assert g3.trimmed_mean([.3]) == pytest.approx(.3)
    assert g3.trimmed_mean([1, 1, 1]) == pytest.approx(1)


def _dominated(categories=tuple("abcdefg"), n=10):
    """clahe rescues every state of one category and none elsewhere; task2 rescues one state in ten everywhere."""
    w = _frame(categories, n)
    for c in categories:
        rows = w.index[w.category == c]
        if c == categories[0]:
            w.loc[rows, f"none@{g3.LOOK}|correct"] = 0
            for r in g3.RESTORATIONS:
                if r != "classical:clahe":
                    w.loc[rows, f"{r}@{g3.LOOK}|correct"] = 0
            w.loc[rows, [f"{r}@{g3.SECOND}|correct" for r in g3.RESTORATIONS]] = 0
            w.loc[rows[0], f"{g3.LEARNED}@{g3.LOOK}|correct"] = 1
        else:
            w.loc[rows[0], [f"{r}@{g3.LOOK}|correct" for r in g3.RESTORATIONS if r != g3.LEARNED]] = 0
            w.loc[rows[0], [f"{r}@{g3.SECOND}|correct" for r in g3.RESTORATIONS]] = 0
    return w


def test_table_policy_resists_one_dominating_category():
    w = _dominated()
    policy = g3.TablePolicy.fit(w, _AxisModel(), COSTS)
    assert policy.table == {"blur": (g3.LEARNED, "none", .5)}
    assert g3.Fixed.fit(w, COSTS, g3.RESTORATIONS).choice == ("classical:clahe", "none", .5)  # the pooled mean
    applied = policy.apply(w, COSTS)
    assert np.allclose(applied.cost, COSTS["gate"] + .5)


def test_unseen_axis_neither_restores_nor_looks_again():
    w = _frame(n=3, conf=.55)
    policy = g3.TablePolicy(_AxisModel(), {"noise": ("classical:clahe", "same", 1.0)}, gate_price=.1)
    restoration, mode, tau = policy.decide(w)
    assert list(restoration) == ["none"] * 3 and list(mode) == ["none"] * 3 and list(tau) == [.5] * 3
    applied = policy.apply(w, COSTS)
    assert not applied.reinspect.any() and np.allclose(applied.cost, .1)


def test_cascade_never_restores_and_ties_go_to_the_smaller_tau():
    w = _frame(n=10, conf=.55)
    free = {**COSTS, "second_pass": 0.}
    assert g3.Fixed.fit(w, free).choice == ("none", "none", .5)
    w.loc[:4, f"none@{g3.LOOK}|correct"] = 0  # the second look rescues these at no cost
    assert g3.Fixed.fit(w, free).choice == ("none", "none", .6)
    assert g3.Fixed.fit(w, COSTS).apply(w, COSTS).restoration.eq("none").all()
    assert g3.Fixed.fit(w, COSTS).apply(w, COSTS).cost.max() <= COSTS["second_pass"]  # no gate price


def test_harm_reduction_baseline_counts_the_learned_restorer():
    w = _frame(n=10)
    w.loc[:4, f"{g3.LEARNED}@{g3.LOOK}|correct"] = 0
    applied = g3.outcomes(w, "classical:clahe", "none", .5, COSTS)
    metrics = g3.restoration_metrics(w, applied, COSTS)
    assert metrics["baseline_restoration_harmful_rate"] == pytest.approx(.5 / 5)
    assert metrics["restoration_harm_reduction"] == pytest.approx(1.)
    none = g3.restoration_metrics(w, g3.outcomes(w, "none", "none", .5, COSTS), COSTS)
    assert none["restoration_rate"] == 0 and not none["restoration_useful"] and none["min_restorations_per_category"] == 0


def test_oracle_prices_each_path_as_paid():
    w = _frame(n=1)
    for r in g3.RESTORATIONS:
        w[f"{r}@{g3.LOOK}|correct"] = 0
    w[f"none@{g3.LOOK}|correct"] = 0
    for r in g3.RESTORATIONS:
        w[f"{r}@{g3.SECOND}|correct"] = int(r == g3.LEARNED)
    expected = 1 - g3.COST_WEIGHT * (COSTS["second_pass"] + .5)
    assert g3.oracle_utility(w, COSTS)[0] == pytest.approx(expected)
    w[f"none@{g3.SECOND}|correct"] = 1
    assert g3.oracle_utility(w, COSTS)[0] == pytest.approx(1 - g3.COST_WEIGHT * COSTS["second_pass"])


def test_development_record_cannot_pass_on_noise():
    maps = {c: {f"{r}@{s}": 0. for r in g3.RESTORATIONS for s in g3.SIZES} for c in g3.CATEGORIES}
    w = g3.recalibrated(_ledger(per_category=6, seed=4), maps)
    record = g3.development_record(w, _AxisModel(), COSTS, 1 / 3)
    assert set(record["rules"]) == {"harm_at_half_anomalous", "gain_over_cascade_at_mix", "restoration_rate",
                                    "restoration_useful", "restoration_harm_reduction", "restored_per_category",
                                    "sequential_headroom", "leave_one_category_out", "deployment_feasibility"}
    assert set(record["loco_gain_over_stop"]) == set(g3.CATEGORIES)
    assert not record["qualifies"] and record["failed"]
    assert record["states"] == len(w) and "report_only_gain_over_best_fixed" in record


# --- scoring --------------------------------------------------------------------------

class _MeanRunner:
    def predict(self, batch):
        return SimpleNamespace(prob=batch.mean(dim=(1, 2, 3)).numpy())


class _Identity:
    def apply(self, raw):
        return raw


def test_score_lays_out_every_restoration_and_look(tmp_path):
    import torch
    from PIL import Image
    from activevision.data.mvtec import to_tensor

    class Invert(torch.nn.Module):
        def forward(self, x):
            return 1 - x

    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 256, (600, 640, 3), dtype=np.uint8)).save(tmp_path / "s.png")
    looks = {size: (_MeanRunner(), _Identity()) for size in g3.SIZES}
    restorers = g1.Restorers()
    table = g3.score(looks, Invert().eval(), restorers, [{"path": str(tmp_path / "s.png"), "source_sha256": "sha",
                                                           "label": 1}], "Copper_Stator", "validation", "cpu")
    assert list(table.columns) == g3.ledger_columns()
    assert list(table.state_id) == [g1.state_id("sha", a, s) for a, s in g1.CONDITIONS]
    source = g1.source_image(tmp_path / "s.png")

    def mean(image):
        return float(to_tensor(np.ascontiguousarray(image)).mean())
    for (axis, severity), row in zip(g1.CONDITIONS, table.itertuples(index=False)):
        row = row._asdict() if hasattr(row, "_asdict") else dict(zip(table.columns, row))
        row = dict(zip(table.columns, table[table.state_id == g1.state_id("sha", axis, severity)].iloc[0]))
        base = g1.degraded(source, "sha", axis, severity)
        small = g1.view(base, g3.LOOK)
        assert row["label"] == 1 and row["split"] == "validation"
        assert row["v2_noise"] == pytest.approx(gate.statistics(small)["v2_noise"])
        assert row[f"none@{g3.LOOK}|clean"] == pytest.approx(mean(small), abs=1e-5)
        assert row[f"none@{g3.SECOND}|clean"] == pytest.approx(mean(base), abs=1e-5)
        r = "classical:unsharp"
        assert row[f"{r}@{g3.LOOK}|clean"] == pytest.approx(mean(restorers.restore(small, r)), abs=1e-5)
        assert row[f"{r}@{g3.SECOND}|clean"] == pytest.approx(mean(restorers.restore(base, r)), abs=1e-5)
        inverted = 255 - base
        assert row[f"{g3.LEARNED}@{g3.SECOND}|clean"] == pytest.approx(mean(inverted), abs=1e-5)
        assert row[f"{g3.LEARNED}@{g3.LOOK}|clean"] == pytest.approx(mean(g1.view(inverted, g3.LOOK)), abs=1e-5)


# --- prices and stage guards ---------------------------------------------------------

def test_prices_combine_g1_g2_and_g3(tmp_path, monkeypatch):
    for name in ("g1", "g2", "g3"):
        (tmp_path / name).mkdir()
    (tmp_path / "g1" / "costs.json").write_text(json.dumps({"restoration": {
        **{f"{r}@{g1.LOOK}": p for r, p in R128.items()}, **{f"{r}@{g1.REINSPECT}": 9. for r in R128}}}))
    (tmp_path / "g2" / "costs.json").write_text(json.dumps({"second_pass": 1.088}))
    (tmp_path / "g3" / "costs.json").write_text(json.dumps({"gate": .1003, g3.LEARNED: .497, "classical_512": R512}))
    monkeypatch.setattr(g3, "G1", tmp_path / "g1")
    monkeypatch.setattr(g3, "G2", tmp_path / "g2")
    p = g3.prices(tmp_path / "g3")
    assert p["gate"] == .1003 and p["second_pass"] == 1.088
    assert p["restoration"][f"{g3.LEARNED}@{g3.LOOK}"] == p["restoration"][f"{g3.LEARNED}@{g3.SECOND}"] == .497
    assert p["restoration"][f"classical:clahe@{g3.LOOK}"] == R128["classical:clahe"]
    assert p["restoration"][f"classical:clahe@{g3.SECOND}"] == R512["classical:clahe"]
    assert not any(k.endswith(f"@{g1.REINSPECT}") for k in p["restoration"])


def test_stages_run_once_and_in_order(tmp_path, monkeypatch):
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(FileExistsError):
        g3.write_plan(tmp_path)
    with pytest.raises(ValueError, match="measure costs first"):
        g3.run(tmp_path / "plan.json")
    (tmp_path / "costs.json").write_text("{}")
    with pytest.raises(FileExistsError):
        g3.costs(tmp_path / "plan.json")
    (tmp_path / "policy").mkdir()
    with pytest.raises(FileExistsError):
        g3.fit(tmp_path / "plan.json", tmp_path / "policy")
    with pytest.raises(ValueError, match="authorize-confirmation"):
        g3.confirm(authorize=False)
    monkeypatch.setattr(g3, "load_policy", lambda directory=None: ({}, None, None))
    monkeypatch.setattr(g3, "verify", lambda plan_path: ({}, {}))
    (tmp_path / "policy" / "review.json").write_text(json.dumps({"status": "CALIBRATION_NO_GO"}))
    with pytest.raises(ValueError, match="calibration did not pass"):
        g3.seal(tmp_path / "plan.json", tmp_path / "policy", tmp_path / "seal.json")
    assert not (tmp_path / "seal.json").exists()


def test_verify_refuses_a_changed_binding(tmp_path):
    from activevision.artifacts import sha256_file
    look = tmp_path / "look.pt"
    look.write_bytes(b"weights")
    plan = {"schema": g3.PLAN_SCHEMA, "categories": list(g3.CATEGORIES), "provenance": g3._provenance(),
            "bindings": {"look": {"path": str(look), "sha256": sha256_file(look)},
                         "spec": {"path": str(look), "sha256": "later notes are allowed"}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    look.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="bound look changed"):
        g3.verify(tmp_path / "plan.json")
    with pytest.raises(ValueError, match="not a g3 plan"):
        (tmp_path / "other.json").write_text(json.dumps({**plan, "schema": "cad3_g2_plan_v1"}))
        g3.verify(tmp_path / "other.json")


def test_verdict_uses_the_frozen_v5_gate_and_names_g3():
    from activevision.decision.protocol import load_voi_protocol
    rules = load_voi_protocol(g1.ROOT / g1.PROTOCOL).go_no_go
    metrics = {"mean_stop_correct": .7, "gain_over_stop": .03, "cascade_gain_over_stop": .01, "harmful_action_rate": .03,
               "restoration_harm_reduction": .4, "restoration_rate": .5, "min_restorations_per_category": 100,
               "sequential_oracle_gain": .1, "sources": 1050, "restoration_useful": True}
    folds, risk = {c: .02 for c in g3.CATEGORIES}, {"supported": True, "evaluation_selective_risk": .08,
                                                     "evaluation_coverage": .7}
    assert g3.verdict(metrics, folds, risk, rules, 250)["status"] == "CAD3_G3_RESEARCH_AND_DEPLOYMENT_GO"
    one_fold = g3.verdict(metrics, {**folds, g3.CATEGORIES[2]: .009}, risk, rules, 250)
    assert one_fold["status"] == "CAD3_G3_RESEARCH_NO_GO"
    blocked = g3.verdict(metrics, folds, {**risk, "evaluation_selective_risk": .11}, rules, 250)
    assert blocked["status"] == "CAD3_G3_RESEARCH_GO_DEPLOYMENT_BLOCKED"


# --- the bound checkpoints ---------------------------------------------------------------

@pytest.mark.skipif(not (g1.ROOT / g3.RESTORER).exists(), reason="exploration checkpoint not present")
def test_bound_restorer_loads_and_both_entry_points_agree():
    from activevision.experiments import cad3_g3_restorer as restorer
    net, meta = restorer.load(g1.ROOT / g3.RESTORER, "cpu")
    assert meta["unshuffle"] == 4 and meta["width"] == 32
    image = np.random.default_rng(0).integers(0, 256, (g3.SECOND, g3.SECOND, 3), dtype=np.uint8)
    one = restorer.restore_one(net, image, "cpu")
    assert one.shape == image.shape and one.dtype == np.uint8
    gap = np.abs(restorer.restore(net, [image], "cpu")[0].astype(int) - one.astype(int))
    assert gap.max() <= 1 and (gap > 0).mean() < 1e-4  # the priced step and the scorer differ only by rounding ties
