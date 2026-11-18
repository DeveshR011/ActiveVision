"""MPDD g5: 3CAD g5's confirmed design, refitted on MPDD.

Spec: docs/superpowers/specs/2026-11-18-mpdd-g5-design.md (pre-registered 2026-11-18). MPDD g5 binds m1's frozen
plan and pools, and applies g5's design to them: the population (each source clean, under low light and under blur),
the menu with task2_fused, the per-axis table, the prices and the frozen v5 gate. What g5 fitted to 3CAD is refitted
on MPDD by g5's rules: the looks, the recogniser and its price, the recalibration and the policy. g1 to g5, g3's gate
and restorer, and m1 are imported, never edited, because their seals and m1's contract bind their hashes. Stages:

- ``plan``: bind m1's plan, classifier records and CutPaste positives, g1's, g2's and g3's frozen prices, g3's task2
  restorer and the spec, and check m1's pool sizes against the spec's;
- ``audit``: sizes, content hashes and difference hashes of every MPDD file, before anything is scored;
- ``costs``: the recogniser's table on m1's training pool, the recogniser, and the gate's price;
- ``train``: the 12 looks, by g3's clean-pilot recipe with m1's CutPaste positives, keeping the last epoch;
- ``run``: score validation and development, three states per source;
- ``fit``: cross-fitted recalibration, g1's development rules with the per-category bootstrap rule; on a pass, the
  report-only development bootstrap, the final shifts, the policy, the cascade and the six category-fold policies;
- ``calibrate``: calibration outcomes and the review threshold (target 0.10);
- ``screen``: the frozen v5 inspection and research checks on calibration, without the source count; on a pass, the
  report-only calibration forecast;
- ``seal``: bind everything before any hold-out outcome exists;
- ``confirm``: the one-shot hold-out evaluation through the frozen v5 gate, only with the owner's approval.

The policy never sees category or severity. Each category's looks and shifts are part of the looks.
"""

import argparse
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g2 as g2
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate
from activevision.experiments import cad3_g4 as g4
from activevision.experiments import cad3_g5 as g5
from activevision.experiments import mpdd_m1 as m1

ROOT = g1.ROOT
VARIANT = "mpdd_g5"
M1 = m1.OUTPUT
M1_RECORD = Path("artifacts/mpdd_m1_development_result.json")
G1, G2, G3 = g3.G1, g3.G2, g3.OUTPUT
OUTPUT = Path("outputs/mpdd_g5")
POLICY = Path("outputs/mpdd_g5_policy")
SEAL = Path("outputs/mpdd_g5_seal.json")
CONFIRMATION = Path("outputs/mpdd_g5_confirmation")
REGISTRY = Path("artifacts/mpdd_attempts_g5")
EARLIER_REGISTRIES = (m1.REGISTRY,)
SPEC = Path("docs/superpowers/specs/2026-11-18-mpdd-g5-design.md")
PRE_REGISTRATION_COMMIT = "6934aba"
CATEGORIES = m1.CATEGORIES
LOOK, SECOND, SIZES = g3.LOOK, g3.SECOND, g3.SIZES
RESTORATIONS = g5.RESTORATIONS
TABLE_CONDITIONS = g4.TABLE_CONDITIONS
COST_WEIGHT, TARGET_RISK, DELTA, FOLDS = g3.COST_WEIGHT, g3.TARGET_RISK, g3.DELTA, g3.FOLDS
REVIEW_TARGET = TARGET_RISK  # the protocol's 0.10, as m1 registered for MPDD (decision 9)
SYNTHETIC_POSITIVES = m1.SYNTHETIC_POSITIVES  # m1's CutPaste top-up: 60 training positives per category
LOOK_BATCH = 64  # clean_pilot.py's batch at both sizes
FLIP_SEED = 20261108  # clean_pilot.py's flip seed
TABLE_SEED = 20261109  # g4's recogniser_table.py seed
SEED = 20261118  # bootstrap seed
BOOTSTRAP_DRAWS, FORECAST_DRAWS = 2000, 4000
DEVELOPMENT_FOLD_BAR = g1.MIN_LOCO_GAIN  # 0.015
STRESS_FALLS = (.013, .067)  # g4's falls from development to calibration: weakest fold, harm reduction
POOLS = ("train", "val", "development", "calibration")
EXPECTED = {  # (normal, anomalous) per pool: MPDD's published counts under m1's share rule (spec section C)
    "bracket_black": {"holdout": (64, 14), "calibration": (32, 7), "development": (64, 12), "val": (32, 2),
                      "train": (129, 12)},
    "bracket_brown": {"holdout": (42, 15), "calibration": (21, 8), "development": (42, 13), "val": (21, 3),
                      "train": (85, 12)},
    "bracket_white": {"holdout": (28, 9), "calibration": (14, 5), "development": (28, 8), "val": (14, 2),
                      "train": (56, 6)},
    "connector": {"holdout": (32, 4), "calibration": (16, 2), "development": (32, 4), "val": (15, 2),
                  "train": (63, 2)},
    "metal_plate": {"holdout": (16, 21), "calibration": (8, 11), "development": (16, 18), "val": (8, 4),
                    "train": (32, 17)},
    "tubes": {"holdout": (31, 21), "calibration": (15, 10), "development": (31, 17), "val": (15, 4),
              "train": (62, 17)},
}
PLAN_SCHEMA, POLICY_SCHEMA, SEAL_SCHEMA = "mpdd_g5_plan_v1", "mpdd_g5_policy_v1", "mpdd_g5_seal_v1"
SCREEN_PASS, SCREEN_NO_GO = g4.SCREEN_PASS, g4.SCREEN_NO_GO


# --- pools, audit ------------------------------------------------------------------------

def check_counts(m1_plan):
    """m1's pool sizes are the ones the spec derived from MPDD's published counts."""
    for category in CATEGORIES:
        for pool in POOLS:
            got = m1_plan["counts"][category][pool]
            if (got["normal"], got["anomalous"]) != EXPECTED[category][pool]:
                raise ValueError(f"m1's {category}/{pool} has {got}, the spec expects {EXPECTED[category][pool]}")
    held = m1_plan["holdout_counts"]
    expected = tuple(sum(EXPECTED[c]["holdout"][y] for c in CATEGORIES) for y in (0, 1))
    if (held["normal"], held["anomalous"]) != expected or len(m1_plan["reserved_confirmation_hashes"]) != sum(expected):
        raise ValueError("m1's hold-out size differs from the spec's")


def pools(m1_plan, excluded=()):
    """m1's frozen pools, without the sources the audit excludes."""
    excluded = set(excluded)
    return {c: {p: [r for r in m1_plan["categories"][c][p] if r["source_sha256"] not in excluded] for p in POOLS}
            for c in CATEGORIES}


def pool_of(m1_plan):
    """Every MPDD source's pool, by hash."""
    out = {h: "holdout" for h in m1_plan["reserved_confirmation_hashes"]}
    for category in CATEGORIES:
        for pool in POOLS:
            for row in m1_plan["categories"][category][pool]:
                if row["source_sha256"] in out:
                    raise ValueError("a source is in two m1 pools")
                out[row["source_sha256"]] = pool
    return out


def listing(data, category):
    """m1's listing, without hashing: normals from train/good and test/good, anomalies from test/<defect>."""
    base = data / category
    rows = [{"path": str(p.resolve()), "label": 0, "category": category}
            for p in sorted((base / "train" / "good").glob("*.png")) + sorted((base / "test" / "good").glob("*.png"))]
    for folder in sorted(p for p in (base / "test").iterdir() if p.is_dir() and p.name != "good"):
        rows += [{"path": str(p.resolve()), "label": 1, "category": category} for p in sorted(folder.glob("*.png"))]
    return rows


def audit_rules(rows, min_sources=g1.MIN_SOURCES):
    """Decision 3: stop on any file under 512 px; where a category's normal and anomalous sizes differ, keep only its
    most common size (g1's rule); record near-copies (equal difference hashes) without excluding them."""
    small = sorted(r["path"] for r in rows if min(r["width"], r["height"]) < g1.SOURCE)
    excluded, sizes = {}, {}
    for category in sorted({r["category"] for r in rows}):
        part = [r for r in rows if r["category"] == category]
        by_label = {y: sorted({(r["width"], r["height"]) for r in part if r["label"] == y}) for y in (0, 1)}
        counts = Counter((r["width"], r["height"]) for r in part)
        modal = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        differ = by_label[0] != by_label[1]
        if differ:
            excluded.update({r["source_sha256"]: "other_size" for r in part if (r["width"], r["height"]) != modal})
        sizes[category] = {"counts": {f"{w}x{h}": int(n) for (w, h), n in sorted(counts.items())},
                           "normal": [f"{w}x{h}" for w, h in by_label[0]],
                           "anomalous": [f"{w}x{h}" for w, h in by_label[1]],
                           "kept": f"{modal[0]}x{modal[1]}" if differ else "all"}
    groups = {}
    for r in rows:
        groups.setdefault(r["dhash"], []).append(r)
    near = [{"dhash": d, "labels_differ": len({r["label"] for r in m}) > 1,
             "pools_differ": len({r["pool"] for r in m}) > 1,
             "members": [{k: r[k] for k in ("source_sha256", "category", "label", "pool")} for r in m]}
            for d, m in sorted(groups.items()) if len(m) > 1]
    held = [r for r in rows if r["pool"] == "holdout" and r["source_sha256"] not in excluded]
    held_counts = {c: [sum(r["category"] == c and r["label"] == y for r in held) for y in (0, 1)]
                   for c in sorted({r["category"] for r in rows})}
    status = "AUDIT_STOPPED" if small else "AUDIT_NO_GO" if len(held) < min_sources else "AUDIT_PASS"
    return {"status": status, "files": len(rows), "smaller_than_source": small, "sizes": sizes,
            "excluded": dict(sorted(excluded.items())), "near_copies": near,
            "near_copy_sources": sum(len(g["members"]) for g in near),
            "near_copies_across_labels": sum(g["labels_differ"] for g in near),
            "near_copies_across_pools": sum(g["pools_differ"] for g in near),
            "holdout_sources": len(held), "holdout_counts": held_counts,
            "holdout_mix": float(sum(r["label"] for r in held) / len(held)) if held else None}


# --- shifts, rules ---------------------------------------------------------------------

def fit_shifts(parts, mix, categories=CATEGORIES):
    """g3's look shifts (per category, size and restoration) and g5's fusion shift (per category), on the given raw
    states pooled together, weighted to ``mix`` anomalous."""
    w = pd.concat(parts, ignore_index=True)
    w = w[w.category.isin(categories)]
    maps = {}
    for category in categories:
        part = w[w.category == category]
        y = part.label.to_numpy(int)
        maps[category] = {f"{r}@{s}": g3.fit_shift(part[f"{r}@{s}|clean"].to_numpy(float), y, mix)
                          for r in g3.RESTORATIONS for s in SIZES}
    recalibrated = g3.recalibrated(w, maps)
    p = 1 / (1 + np.exp(-g5.fusion_logit(recalibrated)))
    y, category = recalibrated.label.to_numpy(int), recalibrated.category.to_numpy()
    return maps, {c: g3.fit_shift(p[category == c], y[category == c], mix) for c in categories}


def fold_splits(development, folds=FOLDS):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(folds).split(development, groups=development.source_sha256))


def cross_fitted(validation, development, model, costs_now, mix, categories=CATEGORIES, folds=FOLDS):
    """Spec section D, steps 1 and 2: for each development fold, shifts fitted on validation and development outside
    the fold; the table, cascade and best fixed policy fitted on development outside the fold with those shifts; the
    fold scored with them. Returns the out-of-fold outcomes, the out-of-fold recalibrated ledger and each fold's
    shifts."""
    parts = {"policy": [], "cascade": [], "fixed": [], "ledger": []}
    shifts = []
    for k, (inside, held) in enumerate(fold_splits(development, folds)):
        fitting, scored = development.iloc[inside], development.iloc[held]
        if set(fitting.source_sha256) & set(scored.source_sha256):
            raise ValueError("source leakage across folds")
        maps, fusion = fit_shifts([validation, fitting], mix, categories)
        fitted, recalibrated = g5.prepare(fitting, maps, fusion), g5.prepare(scored, maps, fusion)
        parts["policy"].append(g5.TablePolicy.fit(fitted, model, costs_now).apply(recalibrated, costs_now))
        parts["cascade"].append(g5.Fixed.fit(fitted, costs_now).apply(recalibrated, costs_now))
        parts["fixed"].append(g5.Fixed.fit(fitted, costs_now, RESTORATIONS).apply(recalibrated, costs_now))
        parts["ledger"].append(recalibrated)
        shifts.append({"fold": k, "scored_sources": sorted(set(scored.source_sha256)), "maps": maps, "fusion": fusion})
    order = development.state_id.to_numpy()
    out = {k: pd.concat(v).set_index("state_id").loc[order].reset_index() for k, v in parts.items()}
    return out, shifts


def leave_one_category_out(w, model, costs_now):
    """Each category's outcomes under the table fitted on the other categories."""
    return {c: g5.TablePolicy.fit(w[w.category != c], model, costs_now).apply(w[w.category == c], costs_now)
            for c in sorted(set(w.category))}


def fold_bound(applied, bar, stream, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """One category fold: the one-sided 95% source-bootstrap upper bound of its mean utility, normal and anomalous
    sources resampled separately; the fold fails only when the bound is below ``bar``."""
    per = applied.groupby("source_sha256").agg(utility=("utility", "mean"), label=("label", "first"))
    rng = np.random.default_rng([seed, stream])
    totals = np.zeros(draws)
    for y in (0, 1):
        values = per.utility.to_numpy()[per.label.to_numpy() == y]
        if len(values):
            totals += values[rng.integers(0, len(values), (draws, len(values)))].sum(axis=1)
    means = totals / len(per)
    upper = float(np.quantile(means, .95))
    return {"point": float(applied.utility.mean()), "upper_95": upper, "interval_90": [float(np.quantile(means, .05)),
            upper], "bar": float(bar), "passed": bool(upper >= bar), "sources": int(len(per)),
            "anomalous_sources": int(per.label.sum()), "draws": int(draws), "seed": [int(seed), int(stream)]}


def fold_bounds(loco, bar, draws=BOOTSTRAP_DRAWS, seed=SEED):
    return {c: fold_bound(loco[c], bar, i, draws, seed) for i, c in enumerate(sorted(loco))}


def development_record(validation, development, model, costs_now, mix, *, categories=CATEGORIES,
                       review_target=REVIEW_TARGET, cross_fit=True, bootstrap_rule=True, details=False):
    """g1's development rules on the out-of-fold policy. ``cross_fit`` and ``bootstrap_rule`` are MPDD g5's two
    departures (decisions 7 and 10); with both off, this is g5's record with validation-only shifts."""
    if cross_fit:
        oof, shifts = cross_fitted(validation, development, model, costs_now, mix, categories)
        w = oof.pop("ledger")
    else:
        maps, fusion = fit_shifts([validation], mix, categories)
        w, shifts = g5.prepare(development, maps, fusion), [{"maps": maps, "fusion": fusion}]
        oof = g5.out_of_fold(w, model, costs_now)
    metrics = g5.evaluate(w, oof["policy"], oof["cascade"], costs_now, mix, oof["fixed"])
    loco_applied = leave_one_category_out(w, model, costs_now)
    loco = {c: float(a.utility.mean()) for c, a in loco_applied.items()}
    deployment = g2.deployment_feasibility(oof["policy"], target_risk=review_target)
    rules = g1.qualifies(metrics, loco, deployment, len(categories))
    record = {**metrics, "loco_gain_over_stop": loco, "deployment_feasibility": deployment}
    if bootstrap_rule:
        bounds = fold_bounds(loco_applied, DEVELOPMENT_FOLD_BAR)
        record["loco_bounds"] = bounds
        record["report_only_point_rule_leave_one_category_out"] = rules["leave_one_category_out"]
        rules["leave_one_category_out"] = bool(len(bounds) == len(categories)
                                               and all(b["passed"] for b in bounds.values()))
    record.update({"rules": rules, "failed": [k for k, v in rules.items() if not v], "qualifies": all(rules.values())})
    if details:
        return record, {"ledger": w, "oof": oof, "loco": loco_applied, "shifts": shifts}
    return record


def rules_record():
    return {**g1._rules(), "leave_one_category_out": "fails only if the one-sided 95% source-bootstrap upper bound "
            f"of a category fold is below {DEVELOPMENT_FOLD_BAR} ({BOOTSTRAP_DRAWS} draws, seed {SEED}, normal and "
            "anomalous sources resampled separately)", "deployment_target_risk": REVIEW_TARGET,
            "recalibration": "cross-fitted on validation and development outside each fold"}


def _per_source(w, applied, fold, costs_now, accepted=None, cascade=None):
    """Per-source sums of everything a gate check needs, for the joint source bootstraps."""
    stop, first = applied.stop_correct.to_numpy(int), applied.first_correct.to_numpy(int)
    restored = applied.restoration.to_numpy() != "none"
    candidate = sum(((stop == 1) & (w[f"{r}@{LOOK}|correct"].to_numpy(int) == 0)).astype(int)
                    for r in RESTORATIONS[1:])
    restoration = applied.restoration.to_numpy()
    net = first - stop - COST_WEIGHT * (g5.price(costs_now, restoration, LOOK) + g5.extra_cost(w, restoration))
    frame = {"source": w.source_sha256.to_numpy(), "category": w.category.to_numpy(), "label": w.label.to_numpy(),
             "states": 1, "utility": applied.utility.to_numpy(), "fold": fold, "harm": applied.harm.to_numpy(),
             "oracle": g5.oracle_utility(w, costs_now), "restored": restored.astype(int),
             "harmed": (restored & (stop == 1) & (first == 0)).astype(int),
             "helped": (restored & (stop == 0) & (first == 1)).astype(int), "net": np.where(restored, net, 0.),
             "candidate": candidate}
    if cascade is not None:
        frame["cascade"] = cascade.utility.to_numpy()
    if accepted is not None:
        frame["accepted"] = accepted.astype(int)
        frame["accepted_wrong"] = (accepted & (applied.final_correct.to_numpy(int) == 0)).astype(int)
    return pd.DataFrame(frame).groupby(["source", "category", "label"], as_index=False).sum()


def _harm_reduction(s):
    restored = s.restored.sum()
    baseline = s.candidate.sum() / ((len(RESTORATIONS) - 1) * s.states.sum())
    selected = s.harmed.sum() / restored if restored else 0.
    return float(1 - selected / baseline) if restored and baseline > 0 else 0.


def _folds(s):
    by_category = s.groupby("category")
    return by_category.fold.sum() / by_category.states.sum()


def _draw(s, groups, sizes, rng):
    return s.loc[np.concatenate([rng.choice(ix, sizes[c][y]) for (c, y), ix in groups.items()])]


def development_bootstrap(w, oof_policy, loco_applied, costs_now, holdout_counts, draws=FORECAST_DRAWS, seed=SEED):
    """Report-only (spec section E): the development result resampled at the hold-out's per-category sizes; P(harm
    reduction >= 0.25 and every category fold >= 0.01), and the same after g4's falls from development to
    calibration."""
    fold = pd.concat(loco_applied.values()).set_index("state_id").loc[w.state_id.to_numpy()].utility.to_numpy()
    s = _per_source(w, oof_policy, fold, costs_now)
    groups = {(c, y): part.index.to_numpy() for (c, y), part in s.groupby(["category", "label"])}
    rng = np.random.default_rng(seed)
    reductions, lows, folds = [], [], []
    for _ in range(draws):
        d = _draw(s, groups, holdout_counts, rng)
        f = _folds(d)
        reductions.append(_harm_reduction(d))
        lows.append(float(f.min()))
        folds.append(f.to_dict())
    hr, low, folds = np.array(reductions), np.array(lows), pd.DataFrame(folds)
    fold_fall, hr_fall = STRESS_FALLS
    return {"pool": "development, out of fold, report-only", "draws": draws, "seed": seed,
            "sizes": {c: list(v) for c, v in holdout_counts.items()},
            "point_harm_reduction": _harm_reduction(s), "point_folds": {c: float(v) for c, v in _folds(s).items()},
            "p_harm_reduction": float((hr >= .25).mean()), "p_all_folds": float((low >= .01).mean()),
            "p_joint": float(((hr >= .25) & (low >= .01)).mean()),
            "p_joint_after_g4_falls": float(((hr - hr_fall >= .25) & (low - fold_fall >= .01)).mean()),
            "falls": {"fold": fold_fall, "harm_reduction": hr_fall},
            "harm_reduction_interval_95": [float(np.quantile(hr, .025)), float(np.quantile(hr, .975))],
            "p_each_fold": {c: float((folds[c] >= .01).mean()) for c in folds},
            "fold_intervals_95": {c: [float(folds[c].quantile(.025)), float(folds[c].quantile(.975))] for c in folds}}


def _checks(s, rules):
    """Every gate check, plus restoration usefulness, on per-source sums (g4's forecast)."""
    states = s.states.sum()
    folds = _folds(s)
    restored = s.restored.sum()
    gain, cascade = s.utility.sum() / states, s.cascade.sum() / states
    accepted = s.accepted.sum()
    risk = s.accepted_wrong.sum() / accepted if accepted else None
    return {"gain_over_stop": gain >= rules.min_gain_over_stop,
            "gain_over_cascade": gain - cascade >= rules.min_gain_over_cascade,
            "harmful_action_rate": s.harm.sum() / states <= rules.max_harmful_action_rate,
            "restoration_harm_reduction": _harm_reduction(s) >= rules.min_restoration_harm_reduction,
            "restoration_state_coverage": restored / states >= rules.min_restoration_state_coverage,
            "restoration_states_per_category_profile": s.groupby("category").restored.sum().min()
                                                       >= rules.min_restoration_states_per_category_profile,
            "category_heldout_folds": bool((folds >= rules.min_gain_over_stop).all()),
            "sequential_oracle_headroom": (s.oracle.sum() - s.utility.sum()) / states
                                          >= rules.min_sequential_oracle_gain,
            "restoration_useful": bool(s.net.sum() > 0 and s.helped.sum() > s.harmed.sum()),
            "test_selective_risk": risk is not None and risk <= rules.max_test_selective_risk,
            "test_coverage": accepted / states >= rules.min_test_coverage}, folds


def calibration_forecast(w, applied, cascade, fold, costs_now, threshold, rules, calibration_counts, holdout_counts,
                         draws=FORECAST_DRAWS, seed=SEED):
    """Report-only (spec section F): g4's predictive source bootstrap on calibration. Each draw resamples calibration
    sources per category and label at the size whose variance is the calibration estimate's plus the hold-out's
    (1 / n = 1 / calibration + 1 / hold-out), then evaluates every gate check."""
    from activevision.decision.selective import SelectiveThreshold
    accepted = SelectiveThreshold(**threshold).accept(1 - applied.final_conf.to_numpy())
    s = _per_source(w, applied, fold, costs_now, accepted, cascade)
    effective = {c: [max(1, int(round(1 / (1 / calibration_counts[c][y] + 1 / holdout_counts[c][y]))))
                     for y in (0, 1)] for c in calibration_counts}
    point, point_folds = _checks(s, rules)
    groups = {(c, y): part.index.to_numpy() for (c, y), part in s.groupby(["category", "label"])}
    rng = np.random.default_rng(seed)
    passes, reductions, folds = [], [], []
    for _ in range(draws):
        d = _draw(s, groups, effective, rng)
        result, f = _checks(d, rules)
        passes.append(result)
        reductions.append(_harm_reduction(d))
        folds.append(f.to_dict())
    passes, folds = pd.DataFrame(passes), pd.DataFrame(folds)
    research = [c for c in passes if c not in ("test_selective_risk", "test_coverage")]
    return {"pool": "calibration, report-only", "draws": draws, "seed": seed, "effective_sources": effective,
            "point_estimate_passes": {k: bool(v) for k, v in point.items()},
            "point_harm_reduction": _harm_reduction(s),
            "harm_reduction_interval_95": [float(np.quantile(reductions, .025)), float(np.quantile(reductions, .975))],
            "p_each_check": {k: float(v) for k, v in passes.mean().items()},
            "p_research_authorized": float(passes[research].all(axis=1).mean()),
            "p_research_and_deployment": float(passes.all(axis=1).mean()),
            "category_folds": {c: {"calibration": float(point_folds[c]),
                                   "interval_95": [float(folds[c].quantile(.025)), float(folds[c].quantile(.975))]}
                               for c in folds}}


def verdict(metrics, folds, risk, rules, min_sources=None):
    result = g1.verdict(metrics, folds, risk, rules, min_sources)
    return {**result, "status": result["status"].replace("CAD3_G1_", "MPDD_G5_"),
            "risk_interpretation": "measured_on_mpdd_holdout_not_other_datasets"}


def screen_decision(metrics, folds, bounds, risk, rules):
    """The frozen v5 gate's inspection and research checks and restoration usefulness on calibration; the source
    count and the deployment checks are not screened, and each category fold passes unless its one-sided 95%
    source-bootstrap upper bound is below the gate's 0.01 (decision 10)."""
    from activevision.decision.gates import DEPLOYMENT_CHECKS
    result = verdict(metrics, folds, risk, rules, min_sources=0)
    checks = []
    for check in result["checks"]:
        if check["name"] in DEPLOYMENT_CHECKS or check["name"] == "confirmation_sources":
            continue
        if check["name"] == "category_heldout_folds":
            passed = len(bounds) == len(CATEGORIES) and all(b["upper_95"] >= rules.min_gain_over_stop
                                                            for b in bounds.values())
            check = {"name": "category_heldout_folds", "passed": bool(passed),
                     "actual": {c: b["upper_95"] for c, b in bounds.items()}, "required": rules.min_gain_over_stop,
                     "detail": "one-sided 95% source-bootstrap upper bound of every category fold"}
        checks.append(check)
    useful = bool(metrics["restoration_useful"])
    failed = [c["name"] for c in checks if not c["passed"]] + ([] if useful else ["restoration_useful"])
    return {"status": SCREEN_NO_GO if failed else SCREEN_PASS, "failed": failed, "checks": checks,
            "restoration_useful": useful, "not_screened": sorted([*DEPLOYMENT_CHECKS, "confirmation_sources"])}


def escape_rate(applied, threshold):
    """g6's escape rate, reported only: anomalous states accepted automatically and called normal, per anomalous
    state."""
    from activevision.decision.selective import SelectiveThreshold
    accepted = SelectiveThreshold(**threshold).accept(1 - applied.final_conf.to_numpy())
    anomalous = applied.label.to_numpy(int) == 1
    escapes = accepted & anomalous & (applied.final_correct.to_numpy(int) == 0)
    return {"escape_rate": float(escapes.sum() / anomalous.sum()) if anomalous.any() else None,
            "escapes": int(escapes.sum()), "anomalous_states": int(anomalous.sum()), "gate": False}


# --- plan, status --------------------------------------------------------------------------

def _status(directory):
    path = directory / "status.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _set_status(directory, status, **fields):
    from activevision.artifacts import atomic_write_json
    data = {**_status(directory), **fields, "status": status, "confirmation_evaluated": False}
    atomic_write_json(directory / "status.json", data)
    return data


def _check_m1(path=None):
    """m1's plan is the one its development record names, and m1 generated no calibration or hold-out outcome."""
    from activevision.artifacts import sha256_file
    path = path or M1 / "plan.json"
    record = json.loads((ROOT / M1_RECORD).read_text())
    if sha256_file(path) != record["plan_sha256"]:
        raise ValueError("m1's plan is not the one its development record names")
    if any(record.get(k) for k in ("calibration_outcomes_generated", "holdout_outcomes_generated", "sealed",
                                    "confirmation_evaluated")) or list(path.parent.glob("calibration_*")) \
            or m1.SEAL.exists() or m1.CONFIRMATION.exists():
        raise ValueError("m1 generated calibration or hold-out outcomes")
    return m1.verify(path)


def _synthetic(m1_plan):
    """m1's CutPaste positives per category, bound by the hashes its classifier records hold."""
    from activevision.artifacts import sha256_file
    out = {}
    for category in CATEGORIES:
        record = json.loads((M1 / f"classifier_{category}.json").read_text())
        real = EXPECTED[category]["train"]
        if record["real_train"] != sum(real) or record["real_train_positives"] != real[1] \
                or len(record["synthetic_positives"]) != SYNTHETIC_POSITIVES - real[1]:
            raise ValueError(f"m1's {category} classifier record does not match its training pool")
        rows = []
        for path, sha in sorted(record["synthetic_positives"].items()):
            resolved = Path(path).resolve()
            if sha256_file(resolved) != sha:
                raise ValueError(f"m1's CutPaste file changed: {path}")
            rows.append({"path": str(resolved), "source_sha256": sha, "label": 1, "category": category,
                         "synthetic": True})
        if {r["source_sha256"] for r in rows} & {r["source_sha256"] for p in POOLS
                                                 for r in m1_plan["categories"][category][p]}:
            raise ValueError("a CutPaste file equals a real MPDD source")
        out[category] = rows
    return out


def _bindings(m1_plan):
    from activevision.artifacts import sha256_file
    files = {"m1_plan": M1 / "plan.json", "m1_holdout_record": M1 / "holdout" / "record.json",
             "m1_development_record": ROOT / M1_RECORD,
             **{f"m1_classifier_{c}": M1 / f"classifier_{c}.json" for c in CATEGORIES},
             "g1_costs": G1 / "costs.json", "g2_costs": G2 / "costs.json", "g3_costs": G3 / "costs.json",
             "g3_plan": G3 / "plan.json", "restorer": g3.RESTORER, "config": Path(m1_plan["config"]),
             "protocol": Path(m1_plan["protocol"]), "spec": ROOT / SPEC}
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing[:4]}")
    return {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in files.items()}


def write_plan(output=None):
    from activevision.artifacts import atomic_write_json, sha256_file
    output = output or OUTPUT
    if (output / "plan.json").exists():
        raise FileExistsError("the MPDD g5 plan is frozen once")
    m1_plan = _check_m1()
    if sha256_file(M1 / "holdout" / "record.json") != m1_plan["holdout_record_sha256"]:
        raise ValueError("m1's hold-out record changed")
    check_counts(m1_plan)
    g3.verify(G3 / "plan.json")  # g3's frozen prices are the ones its costs stage measured
    synthetic = _synthetic(m1_plan)
    output.mkdir(parents=True, exist_ok=True)
    plan = {"schema": PLAN_SCHEMA, "experiment_variant": VARIANT, "frozen_at": datetime.now(timezone.utc).isoformat(),
            "pre_registration_commit": PRE_REGISTRATION_COMMIT, "bindings": _bindings(m1_plan),
            "synthetic": synthetic, "data_root": m1_plan["data_root"], "config": m1_plan["config"],
            "protocol": m1_plan["protocol"], "categories": list(CATEGORIES),
            "expected_counts": {c: {p: list(v) for p, v in pools_.items()} for c, pools_ in EXPECTED.items()},
            "restorations": list(RESTORATIONS), "statistics": list(gate.STATISTICS), "recogniser": gate.RECOGNISER,
            "table_conditions": [list(c) for c in TABLE_CONDITIONS], "table_seed": TABLE_SEED,
            "population": "per source: clean, and lowlight and blur each at (3, 4, 5)[int(sha256('g4:severity:' + "
                          "axis + ':' + source_sha256), 16) % 3], with g1's degradation seeds on g1's 512 px source",
            "looks": {"recipe": "scripts/exploration/cad3_g3/clean_pilot.py: clean 512 px sources, random flips, "
                                "inverse-frequency class weights, configured epochs, no validation loader (the last "
                                "epoch is kept), temperature and threshold on clean validation",
                      "training": "m1's classifier training pool plus m1's CutPaste positives (60 positives per "
                                  "category)", "batch": LOOK_BATCH, "flip_seed": FLIP_SEED},
            "learned": {"name": g5.LEARNED, "restorer": g5.SOURCE_LEARNED, "fusion_weight": g5.FUSION_WEIGHT,
                        "kappa": g5.KAPPA, "extra_pass_units": g5.EXTRA_PASS},
            "recalibration": "g3's logit shifts and g5's fusion shift, cross-fitted on validation and development "
                             "(spec section D), weighted to the hold-out mix",
            "review_target": REVIEW_TARGET, "tau_grid": list(g3.TAU_GRID), "modes": list(g3.MODES),
            "table_rule": "g3's: per recognised axis, best trimmed mean over training categories (highest dropped)",
            "development_rules": rules_record(),
            "screen": "frozen v5 inspection and research checks and restoration usefulness on calibration, without "
                      "the source count; category folds by the one-sided 95% bootstrap bound at 0.01; stops only",
            "deployment_split": "first hex digit of sha256('cad3_g2:half:' + source_sha256) below 8",
            "bootstrap": {"seed": SEED, "fold_draws": BOOTSTRAP_DRAWS, "forecast_draws": FORECAST_DRAWS},
            "m1_holdout_mix": float(m1_plan["holdout_mix"]),
            "m1_holdout_sources": len(m1_plan["reserved_confirmation_hashes"])}
    atomic_write_json(output / "plan.json", plan)
    _set_status(output, "MPDD_G5_PLANNED")
    return plan


def verify(plan_path):
    from activevision.artifacts import sha256_file
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != PLAN_SCHEMA or tuple(plan["categories"]) != CATEGORIES:
        raise ValueError("not an MPDD g5 plan")
    for name, entry in plan["bindings"].items():
        if name == "spec":
            continue  # later dated notes may be added; the pre-registration commit is recorded
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"bound {name} changed")
    for rows in plan["synthetic"].values():
        for row in rows:
            if sha256_file(Path(row["path"])) != row["source_sha256"]:
                raise ValueError(f"bound CutPaste file changed: {row['path']}")
    m1_plan = m1.verify(Path(plan["bindings"]["m1_plan"]["path"]))
    status = _status(plan_path.parent)
    for name, key in (("audit.json", "audit_sha256"), ("recogniser_table.csv", "recogniser_table_sha256"),
                      ("costs.json", "costs_sha256"), ("looks.json", "looks_sha256")):
        path = plan_path.parent / name
        if path.exists() and sha256_file(path) != status.get(key):
            raise ValueError(f"{name} changed after it was written")
    return plan, m1_plan


def _audit(directory):
    path = directory / "audit.json"
    if not path.exists():
        raise ValueError("run the audit first")
    data = json.loads(path.read_text())
    if data["status"] != "AUDIT_PASS":
        raise ValueError(f"the audit ended {data['status']}")
    return data


def audit(plan_path=None):
    """Decision 3: reads every MPDD file's size, content hash, difference hash and folder; scores nothing."""
    from concurrent.futures import ProcessPoolExecutor
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    plan_path = plan_path or OUTPUT / "plan.json"
    directory = plan_path.parent
    if (directory / "audit.json").exists():
        raise FileExistsError("the audit runs once")
    plan, m1_plan = verify(plan_path)
    data = Path(plan["data_root"])
    if tuple(sorted(p.name for p in data.iterdir() if p.is_dir())) != CATEGORIES:
        raise ValueError("unexpected MPDD categories")
    rows = [r for c in CATEGORIES for r in listing(data, c)]
    with ProcessPoolExecutor(g1.CACHE_WORKERS) as pool:
        facts = list(pool.map(g1.image_facts, [r["path"] for r in rows], chunksize=16))
    rows = [{**r, **f} for r, f in zip(rows, facts)]
    where = pool_of(m1_plan)
    if len({r["source_sha256"] for r in rows}) != len(rows) or {r["source_sha256"] for r in rows} != set(where):
        raise ValueError("MPDD's files are not the ones m1's plan pooled")
    labels = {r["source_sha256"]: int(r["label"])
              for c in CATEGORIES for p in POOLS for r in m1_plan["categories"][c][p]}
    for r in rows:
        r["pool"] = where[r["source_sha256"]]
        if r["source_sha256"] in labels and labels[r["source_sha256"]] != r["label"]:
            raise ValueError("a folder label differs from m1's")
    result = audit_rules(rows)
    counts = {c: list(v) for c, v in result["holdout_counts"].items()}
    if not result["excluded"]:
        if counts != {c: list(EXPECTED[c]["holdout"]) for c in CATEGORIES} \
                or result["holdout_mix"] != float(m1_plan["holdout_mix"]):
            raise ValueError("the hold-out's folder labels differ from m1's plan")
    columns = ["path", "source_sha256", "category", "label", "pool", "width", "height", "dhash"]
    atomic_write_csv(directory / "audit.csv", pd.DataFrame(rows, columns=columns))
    record = {**result, "audit_csv_sha256": sha256_file(directory / "audit.csv"),
              "read": "headers, content hashes and 16 x 16 thumbnails of every file, calibration and hold-out "
                      "included; no image was scored", "audited_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(directory / "audit.json", record)
    status = "MPDD_G5_AUDITED" if record["status"] == "AUDIT_PASS" else record["status"]
    _set_status(directory, status, audit_sha256=sha256_file(directory / "audit.json"))
    if record["status"] == "AUDIT_STOPPED":
        raise ValueError(f"{len(record['smaller_than_source'])} files are smaller than {g1.SOURCE} px")
    return {k: v for k, v in record.items() if k not in ("near_copies",)}


# --- costs ------------------------------------------------------------------------------

def _table_job(item):
    """g4's recogniser-table recipe for one source: clean, then each fault at 3, 4 and 5 with fresh seeds."""
    from activevision.data.mvtec import load_image
    category, row, index, directory = item
    rng = np.random.default_rng([TABLE_SEED, index])
    clean = load_image(g1.cache_path(Path(directory), row))
    out = []
    for axis, severity in TABLE_CONDITIONS:
        image = g1.degraded(clean, row["source_sha256"], axis, severity, seed=int(rng.integers(2 ** 31))) \
            if severity else clean
        out.append({"category": category, "source_sha256": row["source_sha256"], "axis": axis, "severity": severity,
                    **gate.statistics(g1.view(image, LOOK))})
    return out


def recogniser(path=None):
    """The three-class recogniser, trained from the bound training-pool table (deterministic)."""
    table = pd.read_csv(path or OUTPUT / "recogniser_table.csv")
    if set(zip(table.axis, table.severity.astype(int))) != set(TABLE_CONDITIONS) \
            or (table.groupby("source_sha256").size() != len(TABLE_CONDITIONS)).any():
        raise ValueError("unexpected recogniser table")
    return gate.train_recogniser(table)


def costs(plan_path=None):
    """The recogniser's table and the gate's price, before any image is scored; every other price is bound."""
    import torch
    from concurrent.futures import ProcessPoolExecutor
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
    plan_path = plan_path or OUTPUT / "plan.json"
    directory = plan_path.parent
    if (directory / "costs.json").exists():
        raise FileExistsError("MPDD g5 costs are measured once")
    _, m1_plan = verify(plan_path)
    excluded = _audit(directory)["excluded"]
    if not torch.cuda.is_available():
        raise RuntimeError("prices are measured on the GPU")
    rows = [r for c in CATEGORIES for r in pools(m1_plan, excluded)[c]["train"]]
    table_path = directory / "recogniser_table.csv"
    if not table_path.exists():
        g1.cache_sources(directory, rows)
        items = [(r["category"], r, i, str(directory)) for i, r in enumerate(rows)]
        with ProcessPoolExecutor(g1.CACHE_WORKERS) as pool:
            table = pd.DataFrame([x for part in pool.map(_table_job, items, chunksize=8) for x in part])
        atomic_write_csv(table_path, table)
        _set_status(directory, "MPDD_G5_TABLE_WRITTEN", recogniser_table_sha256=sha256_file(table_path))
    table = pd.read_csv(table_path)
    expected = {r["source_sha256"] for r in rows}
    if len(table) != len(rows) * len(TABLE_CONDITIONS) or set(table.source_sha256) != expected:
        raise ValueError("the recogniser table is not m1's training pool")
    model = recogniser(table_path)
    call = gate.gate_call(gate.FastRecogniser(model))
    view = np.random.default_rng(0).integers(0, 255, (LOOK, LOOK, 3), dtype=np.uint8)  # g3's first draw
    runner = ClassifierRunner(BinaryClassifier("resnet18", pretrained=False), device="cuda")
    runner.warmup(LOOK)
    batch = torch.zeros(1, 3, LOOK, LOOK)

    def unit_round():
        start = time.perf_counter()
        for _ in range(g3.PRICE_ITERATIONS):
            runner.predict(batch)
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / g3.PRICE_ITERATIONS

    def gate_round():
        start = time.perf_counter()
        for _ in range(g3.PRICE_ITERATIONS):
            call(view)
        return (time.perf_counter() - start) / g3.PRICE_ITERATIONS

    for _ in range(20):
        call(view)
    gate_price, gate_rounds, gate_unit = g3._interleaved(unit_round, gate_round)
    data = {"unit": f"resnet18 forward pass at {LOOK} px, batch 1", "gate": gate_price, "gate_rounds": gate_rounds,
            "gate_unit_seconds": gate_unit, "recogniser_classes": [str(c) for c in model.classes_],
            "recogniser_sources": len(rows), "recogniser_states": int(len(table)),
            "recogniser_table_sha256": sha256_file(table_path),
            "interleaving": f"{g3.PRICE_ROUNDS} rounds of {g3.PRICE_ITERATIONS} iterations, median of per-round ratios",
            "gate_step": "statistics of a uint8 128 px view, then the vectorised recogniser",
            "bound_prices": "classical at 128 px: g1; classical at 512 px and task2: g3; second look: g2",
            "inputs": "random uint8, seed 0", "device": torch.cuda.get_device_name(),
            "measured_before_scoring": True, "measured_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(directory / "costs.json", data)
    _set_status(directory, "MPDD_G5_COSTS_MEASURED", costs_sha256=sha256_file(directory / "costs.json"))
    return data


def prices(directory=None):
    """g3's frozen prices (g1's classical at 128 px, g3's at 512 px and task2, g2's second look) with MPDD g5's gate;
    task2_fused restores with task2, so it is priced as task2 at both sizes (paid once), as in g5."""
    own = json.loads(((directory or OUTPUT) / "costs.json").read_text())
    costs_now = {**g3.prices(G3), "gate": float(own["gate"])}
    for size in SIZES:
        task2 = costs_now["restoration"][f"{g5.SOURCE_LEARNED}@{size}"]
        costs_now["restoration"][f"{g5.LEARNED}@{size}"] = float(task2)
    return costs_now


# --- looks ------------------------------------------------------------------------------

def look_path(directory, category, size):
    return directory / "looks" / f"look_{category}_{size}.pt"


class CleanViews:
    """clean_pilot.py's dataset over cached 512 px sources at one size; training adds random flips only."""

    def __init__(self, rows, size, train, directory):
        import torch
        self.items = [(str(g1.cache_path(Path(directory), r)), int(r["label"])) for r in rows]
        self.train, self.image_size = bool(train), int(size)
        self.state = torch.tensor([0], dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch):
        self.state[0] = int(epoch)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from activevision.data.mvtec import load_image, to_tensor
        path, label = self.items[index]
        out = g1.view(load_image(Path(path)), self.image_size)
        if self.train:
            rng = np.random.default_rng([FLIP_SEED, int(self.state[0]), index])
            if rng.random() < .5:
                out = out[:, ::-1]
            if rng.random() < .5:
                out = out[::-1]
        return {"image": to_tensor(np.ascontiguousarray(out)), "label": label}


def _predict(runner, images, chunk=32):
    import torch
    out = []
    for i in range(0, len(images), chunk):
        out.extend(np.asarray(runner.predict(torch.stack(images[i:i + chunk])).prob).tolist())
    return np.asarray(out)


def train_look(directory, category, size, rows_train, rows_val, config, plan_hash):
    """clean_pilot.py's recipe, without a validation loader so the last epoch is kept (decision 4)."""
    import torch
    from torch.utils.data import DataLoader
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.calibration import fit_calibration
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner, train_classifier
    from activevision.seeding import set_seed
    path = look_path(directory, category, size)
    record = path.with_suffix(".json")
    if path.exists() and record.exists():
        meta = json.loads(record.read_text())
        if meta.get("plan_sha256") != plan_hash or meta.get("look_sha256") != sha256_file(path):
            raise ValueError(f"{path.name} belongs to another plan or changed")
        return meta
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [int(r["label"]) for r in rows_train]
    counts = [max(1, labels.count(0)), max(1, labels.count(1))]
    weights = torch.tensor([len(labels) / (2 * c) for c in counts], dtype=torch.float32)
    train_set, val_set = CleanViews(rows_train, size, True, directory), CleanViews(rows_val, size, False, directory)
    loader = DataLoader(train_set, batch_size=LOOK_BATCH, shuffle=True, num_workers=g1.LOADER_WORKERS,
                        persistent_workers=True, pin_memory=True, generator=torch.Generator().manual_seed(0))
    set_seed(0)
    model = BinaryClassifier(config.backbone, pretrained=config.pretrained, allow_random_fallback=False)
    started = time.time()
    print(f"Training {category} at {size} px: {len(labels)} train ({sum(labels)} anomalous, "
          f"{sum(bool(r.get('synthetic')) for r in rows_train)} CutPaste)", flush=True)
    history = train_classifier(model, loader, None, epochs=config.epochs, learning_rate=config.learning_rate,
                               weight_decay=config.weight_decay, device=config.device, class_weights=weights,
                               verbose=True)
    runner = ClassifierRunner(model, device=config.device)
    val_labels = np.asarray([int(r["label"]) for r in rows_val])
    val_probs = _predict(runner, [val_set[i]["image"] for i in range(len(val_set))])
    calibration = fit_calibration(val_labels, val_probs)
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "calibration": calibration.to_dict(), "history": history}, temporary)
    os.replace(temporary, path)
    meta = {"plan_sha256": plan_hash, "look_sha256": sha256_file(path), "category": category, "size": size,
            "train_sources": len(labels), "train_anomalous": int(sum(labels)),
            "train_cutpaste": int(sum(bool(r.get("synthetic")) for r in rows_train)), "val_sources": len(rows_val),
            "val_anomalous": int(val_labels.sum()), "epochs": int(config.epochs), "kept": "last epoch",
            "calibration": calibration.to_dict(), "final_train_loss": history["train_loss"][-1],
            "minutes": (time.time() - started) / 60}
    atomic_write_json(record, meta)
    del model, runner, loader
    torch.cuda.empty_cache()
    return meta


def train(plan_path=None):
    """The 12 looks; resumable per look; reads only m1's classifier pool and CutPaste files."""
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.experiments.run_liveness import run_heartbeat
    plan_path = plan_path or OUTPUT / "plan.json"
    directory = plan_path.parent
    if (directory / "looks.json").exists():
        raise FileExistsError("the looks are trained once")
    if not (directory / "costs.json").exists():
        raise ValueError("price the gate first: it is frozen before anything is scored")
    with run_heartbeat(directory):
        plan, m1_plan, config = _runtime(plan_path)
        split = pools(m1_plan, _audit(directory)["excluded"])
        plan_hash = sha256_file(plan_path)
        records = {}
        for category in CATEGORIES:
            rows_train = split[category]["train"] + plan["synthetic"][category]
            rows_val = split[category]["val"]
            g1.cache_sources(directory, rows_train + rows_val)
            for size in SIZES:
                records[f"look_{category}_{size}"] = train_look(directory, category, size, rows_train, rows_val,
                                                                config, plan_hash)
        looks = {name: {"path": str(look_path(directory, r["category"], r["size"]).resolve()),
                        "sha256": r["look_sha256"]} for name, r in records.items()}
        atomic_write_json(directory / "looks.json", {"plan_sha256": plan_hash, "looks": looks, "records": records})
        _set_status(directory, "MPDD_G5_LOOKS_TRAINED", looks_sha256=sha256_file(directory / "looks.json"))
        return {"looks": {k: v["sha256"] for k, v in looks.items()}}


def _looks(directory):
    from activevision.artifacts import sha256_file
    looks = json.loads((directory / "looks.json").read_text())["looks"]
    for name, entry in looks.items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"{name} changed after training")
    return looks


# --- scoring ------------------------------------------------------------------------------

def _score_split(plan_path, config, split, sources_for, blocks):
    """g4's frozen scorer with MPDD g5's looks, one block per category, resumable; returns the validated ledger."""
    import torch
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.experiments import cad3_g3_restorer as restorer
    plan_hash = sha256_file(plan_path)
    looks = _looks(plan_path.parent)
    net, restorers = None, g1.Restorers()
    blocks.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        block = blocks / f"{split}_{category}.csv"
        if block.exists() and block.with_suffix(".json").exists():
            meta = json.loads(block.with_suffix(".json").read_text())
            if meta.get("plan_sha256") != plan_hash or meta.get("csv_sha256") != sha256_file(block):
                raise ValueError(f"{block.name} belongs to another plan or changed")
            continue
        if net is None:
            net, _ = restorer.load(g3.RESTORER, config.device)
        loaded = {size: g3.load_look(Path(looks[f"look_{category}_{size}"]["path"]), config) for size in SIZES}
        started = time.time()
        table = g4.score(loaded, net, restorers, sources_for(category), category, split, config.device)
        atomic_write_csv(block, table)
        atomic_write_json(block.with_suffix(".json"), {"plan_sha256": plan_hash, "csv_sha256": sha256_file(block),
                                                       "states": int(len(table))})
        print(f"Scored {category} {split}: {len(table)} states in {(time.time() - started) / 60:.1f} min", flush=True)
        del loaded
        torch.cuda.empty_cache()
    w = pd.concat([pd.read_csv(blocks / f"{split}_{c}.csv") for c in CATEGORIES], ignore_index=True)
    g4.validate_ledger(w, split)
    return w


def _runtime(plan_path):
    import torch
    from activevision.rl.config import load_rl_config
    plan, m1_plan = verify(plan_path)
    config, _, _ = load_rl_config(Path(plan["config"]))
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA unavailable; refusing silent long CPU work")
    return plan, m1_plan, config


def _implementation():
    from activevision import calibration
    from activevision.artifacts import sha256_file
    from activevision.data import mvtec
    from activevision.models import classifier
    return {**g5._implementation(), "m1": sha256_file(Path(m1.__file__)),
            "classifier": sha256_file(Path(classifier.__file__)),
            "calibration": sha256_file(Path(calibration.__file__)), "mvtec": sha256_file(Path(mvtec.__file__)),
            "mpdd_g5": sha256_file(Path(__file__))}


def _contract(plan_path):
    from activevision.artifacts import sha256_file
    directory = plan_path.parent
    plan = json.loads(plan_path.read_text())
    return {"plan_sha256": sha256_file(plan_path), "audit_sha256": sha256_file(directory / "audit.json"),
            "costs_sha256": sha256_file(directory / "costs.json"),
            "looks_sha256": sha256_file(directory / "looks.json"),
            "config_sha256": sha256_file(Path(plan["config"])), "implementation_sha256": _implementation()}


def run(plan_path=None):
    """Validation and development outcomes; never touches calibration or the hold-out."""
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.experiments.run_liveness import run_heartbeat
    plan_path = plan_path or OUTPUT / "plan.json"
    directory = plan_path.parent
    if _status(directory).get("status") == "MPDD_G5_DEVELOPMENT_READY":
        raise FileExistsError("validation and development are scored once")
    if not (directory / "looks.json").exists():
        raise ValueError("train the looks first")
    with run_heartbeat(directory):
        _, m1_plan, config = _runtime(plan_path)
        contract = _contract(plan_path)
        contract_path = directory / "runner_contract.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("runner or plan changed; use a new versioned experiment")
        atomic_write_json(contract_path, contract)
        split = pools(m1_plan, _audit(directory)["excluded"])
        ledgers = {}
        for name, pool in (("validation", "val"), ("development", "development")):
            w = _score_split(plan_path, config, name, lambda c, pool=pool: split[c][pool], directory)
            atomic_write_csv(directory / f"{name}_ledger.csv", w)
            ledgers[name] = sha256_file(directory / f"{name}_ledger.csv")
        return _set_status(directory, "MPDD_G5_DEVELOPMENT_READY", validation_ledger_sha256=ledgers["validation"],
                           ledger_sha256=ledgers["development"])


def _ready(plan_path, split):
    from activevision.artifacts import sha256_file
    plan, m1_plan = verify(plan_path)
    directory = plan_path.parent
    path = directory / f"{split}_ledger.csv"
    if split in ("validation", "development"):
        status = _status(directory)
        key = "validation_ledger_sha256" if split == "validation" else "ledger_sha256"
        if status.get("status") != "MPDD_G5_DEVELOPMENT_READY" or sha256_file(path) != status[key]:
            raise ValueError(f"{split} ledger is not ready or changed")
    w = pd.read_csv(path)
    g4.validate_ledger(w, split)
    pool = {"validation": "val", "development": "development", "calibration": "calibration"}[split]
    expected = {r["source_sha256"] for c in CATEGORIES for r in pools(m1_plan, _audit(directory)["excluded"])[c][pool]}
    if set(w.source_sha256) != expected:
        raise ValueError(f"{split} rows are not m1's {pool} pool")
    if set(w.source_sha256) & set(m1_plan["reserved_confirmation_hashes"]):
        raise ValueError(f"hold-out source found in {split} rows")
    return plan, m1_plan, w


# --- fit ------------------------------------------------------------------------------------

def _holdout_sizes(audit_record):
    return {c: [int(v) for v in audit_record["holdout_counts"][c]] for c in CATEGORIES}


def fit(plan_path=None, output=None):
    import joblib
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    plan_path, output = plan_path or OUTPUT / "plan.json", output or POLICY
    if output.exists():
        raise FileExistsError("the MPDD g5 policy is fitted once")
    plan, _, validation = _ready(plan_path, "validation")
    _, _, development = _ready(plan_path, "development")
    directory = plan_path.parent
    protocol = load_voi_protocol(Path(plan["protocol"]))
    if protocol.cost_weight != COST_WEIGHT or protocol.target_risk != TARGET_RISK:
        raise ValueError("protocol cost weight or target risk differs from the pre-registered values")
    audit_record = _audit(directory)
    mix, costs_now = float(audit_record["holdout_mix"]), prices(directory)
    model = recogniser(directory / "recogniser_table.csv")
    g3.check_recogniser(model, development)
    record, parts = development_record(validation, development, model, costs_now, mix, details=True)
    record["report_only_axis_accuracy"] = float((model.predict(gate.matrix(development))
                                                 == development.axis.to_numpy()).mean())
    print(f"development: qualifies {record['qualifies']}, failed {record['failed']}", flush=True)
    output.mkdir(parents=True)
    shifts = {"folds": parts["shifts"], "mix": mix, "rule": plan["recalibration"]}
    base = {"schema": POLICY_SCHEMA, "plan_sha256": sha256_file(plan_path),
            "validation_ledger_sha256": sha256_file(directory / "validation_ledger.csv"),
            "ledger_sha256": sha256_file(directory / "development_ledger.csv"),
            "costs_sha256": sha256_file(directory / "costs.json"), "holdout_rows_used": 0}
    if not record["qualifies"]:
        atomic_write_json(output / "recalibration.json", shifts)
        atomic_write_json(output / "selection.json", {"record": record, "rules": rules_record(),
                                                      "review_target": REVIEW_TARGET, "costs": costs_now,
                                                      "holdout_mix": mix})
        atomic_write_json(output / "policy.json", {**base, "status": "DEVELOPMENT_NO_GO", "failed": record["failed"],
                                                   "selection_sha256": sha256_file(output / "selection.json")})
        return {"status": "DEVELOPMENT_NO_GO", "failed": record["failed"], "record": record}
    forecast = development_bootstrap(parts["ledger"], parts["oof"]["policy"], parts["loco"], costs_now,
                                     _holdout_sizes(audit_record))
    atomic_write_json(output / "development_bootstrap.json", forecast)
    maps, fusion = fit_shifts([validation, development], mix)
    shifts["final"] = {"maps": maps, "fusion": fusion}
    atomic_write_json(output / "recalibration.json", shifts)
    atomic_write_json(output / "selection.json", {"record": record, "rules": rules_record(),
                                                  "review_target": REVIEW_TARGET, "costs": costs_now,
                                                  "holdout_mix": mix})
    w = g5.prepare(development, maps, fusion)
    final = g5.TablePolicy.fit(w, model, costs_now)
    cascade = g5.Fixed.fit(w, costs_now)
    folds = {c: g5.TablePolicy.fit(w[w.category != c], model, costs_now) for c in CATEGORIES}
    joblib.dump({"policy": final, "cascade": cascade, "folds": folds}, output / "policy.joblib")
    policy = {**base, "status": "DEVELOPMENT_POLICY_CHOSEN", "table": final.table, "cascade": list(cascade.choice),
              "fold_tables": {c: f.table for c, f in folds.items()}, "costs": costs_now, "cost_weight": COST_WEIGHT,
              "recalibration_sha256": sha256_file(output / "recalibration.json"),
              "selection_sha256": sha256_file(output / "selection.json"),
              "development_bootstrap_sha256": sha256_file(output / "development_bootstrap.json"),
              "policy_joblib_sha256": sha256_file(output / "policy.joblib"),
              "report_only_in_sample": g5.evaluate(w, final.apply(w, costs_now), cascade.apply(w, costs_now),
                                                   costs_now, mix),
              "calibration_evaluated": False, "confirmation_evaluated": False}
    atomic_write_json(output / "policy.json", policy)
    return {"status": policy["status"], "table": final.table, "record": record, "development_bootstrap": forecast}


def load_policy(directory=None):
    """The chosen policy bundle and the final look and fusion shifts."""
    import joblib
    from activevision.artifacts import sha256_file
    directory = directory or POLICY
    policy = json.loads((directory / "policy.json").read_text())
    if policy.get("schema") != POLICY_SCHEMA or policy.get("status") != "DEVELOPMENT_POLICY_CHOSEN":
        raise ValueError("no chosen MPDD g5 policy")
    for name, key in (("selection.json", "selection_sha256"), ("policy.joblib", "policy_joblib_sha256"),
                      ("recalibration.json", "recalibration_sha256"),
                      ("development_bootstrap.json", "development_bootstrap_sha256")):
        if sha256_file(directory / name) != policy[key]:
            raise ValueError(f"{name} changed after fitting")
    final = json.loads((directory / "recalibration.json").read_text())["final"]
    return policy, joblib.load(directory / "policy.joblib"), final["maps"], final["fusion"]


# --- calibration, screen, seal, confirmation -------------------------------------------------

def calibrate(plan_path=None, policy_dir=None):
    """Calibration outcomes and the review threshold; never touches the hold-out."""
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.decision.selective_exact import fit_exact_selective_threshold
    from activevision.experiments.run_liveness import run_heartbeat
    plan_path, policy_dir = plan_path or OUTPUT / "plan.json", policy_dir or POLICY
    policy, bundle, maps, fusion = load_policy(policy_dir)
    directory = plan_path.parent
    if (policy_dir / "review.json").exists():
        raise FileExistsError("the review threshold is fitted once")
    with run_heartbeat(directory):
        _, m1_plan, config = _runtime(plan_path)
        if json.loads((directory / "runner_contract.json").read_text()) != _contract(plan_path):
            raise ValueError("runner changed since development outcomes")
        split = pools(m1_plan, _audit(directory)["excluded"])
        w = _score_split(plan_path, config, "calibration", lambda c: split[c]["calibration"], directory)
        atomic_write_csv(directory / "calibration_ledger.csv", w)
    _, _, raw = _ready(plan_path, "calibration")
    w = g5.prepare(raw, maps, fusion)
    g3.check_recogniser(bundle["policy"].model, w)
    applied = bundle["policy"].apply(w, policy["costs"])
    threshold, tested = fit_exact_selective_threshold(applied.final_correct.to_numpy(),
                                                      1 - applied.final_conf.to_numpy(),
                                                      target_risk=REVIEW_TARGET, delta=DELTA)
    review = {"status": g1.review_status(threshold), "target_risk": REVIEW_TARGET, "protocol_target_risk": TARGET_RISK,
              "delta": DELTA, "supported": threshold is not None,
              "min_calibration_coverage": g1.MIN_CALIBRATION_COVERAGE,
              "threshold": threshold.as_dict() if threshold else None, "tested": tested,
              "calibration_ledger_sha256": sha256_file(directory / "calibration_ledger.csv"),
              "calibration_states": int(len(w)), "calibration_sources": int(w.source_sha256.nunique())}
    atomic_write_json(policy_dir / "review.json", review)
    return review


def screen(plan_path=None, policy_dir=None):
    """The calibration screen: the fitted objects as they are, on calibration; it can only stop MPDD g5. On a pass,
    the report-only calibration forecast."""
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.selective import SelectiveThreshold
    from activevision.decision.selective_exact import evaluate_threshold
    plan_path, policy_dir = plan_path or OUTPUT / "plan.json", policy_dir or POLICY
    if (policy_dir / "screen.json").exists():
        raise FileExistsError("the calibration screen runs once")
    review = json.loads((policy_dir / "review.json").read_text())
    if review.get("status") != "CALIBRATION_PASS":
        raise ValueError("calibration did not pass; the hold-out stays unread")
    policy, bundle, maps, fusion = load_policy(policy_dir)
    plan, m1_plan, raw = _ready(plan_path, "calibration")
    directory = plan_path.parent
    if sha256_file(directory / "calibration_ledger.csv") != review["calibration_ledger_sha256"]:
        raise ValueError("calibration ledger changed after the review threshold")
    protocol = load_voi_protocol(Path(plan["protocol"]))
    w = g5.prepare(raw, maps, fusion)
    g3.check_recogniser(bundle["policy"].model, w)
    costs_now = policy["costs"]
    mix = float(json.loads((policy_dir / "selection.json").read_text())["holdout_mix"])
    applied, cascade = bundle["policy"].apply(w, costs_now), bundle["cascade"].apply(w, costs_now)
    metrics = g5.evaluate(w, applied, cascade, costs_now, mix)
    fold_applied = {c: bundle["folds"][c].apply(w[w.category == c], costs_now) for c in CATEGORIES}
    folds = {c: float(a.utility.mean()) for c, a in fold_applied.items()}
    bounds = fold_bounds(fold_applied, protocol.go_no_go.min_gain_over_stop)
    risk = {"supported": True, **evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                                    applied.final_correct.to_numpy(),
                                                    1 - applied.final_conf.to_numpy())}
    data = {**screen_decision(metrics, folds, bounds, risk, protocol.go_no_go),
            "thresholds": "the frozen v5 gate's (protocol go_no_go), not the development margins",
            "category_folds": folds, "category_fold_bounds": bounds, "metrics": metrics,
            "calibration_risk_in_sample": risk, "report_only_escape_rate": escape_rate(applied, review["threshold"]),
            "calibration_ledger_sha256": review["calibration_ledger_sha256"],
            "review_sha256": sha256_file(policy_dir / "review.json"),
            "policy_refitted": False, "thresholds_retuned": False, "holdout_rows_used": 0}
    atomic_write_json(policy_dir / "screen.json", data)
    if data["status"] == SCREEN_PASS:
        fold = pd.concat(fold_applied.values()).set_index("state_id").loc[w.state_id.to_numpy()].utility.to_numpy()
        split = pools(m1_plan, _audit(directory)["excluded"])
        calibration_counts = {c: [sum(r["label"] == y for r in split[c]["calibration"]) for y in (0, 1)]
                              for c in CATEGORIES}
        forecast = calibration_forecast(w, applied, cascade, fold, costs_now, review["threshold"], protocol.go_no_go,
                                        calibration_counts, _holdout_sizes(_audit(directory)))
        atomic_write_json(policy_dir / "forecast.json", forecast)
        data["forecast"] = forecast
    return data


def seal(plan_path=None, policy_dir=None, output=None):
    """Bind everything the confirmation uses; reads neither hold-out labels nor outcomes."""
    from activevision.artifacts import atomic_write_json, sha256_file
    plan_path, policy_dir, output = plan_path or OUTPUT / "plan.json", policy_dir or POLICY, output or SEAL
    if output.exists():
        raise FileExistsError("the MPDD g5 seal is written once")
    review = json.loads((policy_dir / "review.json").read_text())
    if review.get("status") != "CALIBRATION_PASS":
        raise ValueError("calibration did not pass; the hold-out stays unread")
    screened = json.loads((policy_dir / "screen.json").read_text()) if (policy_dir / "screen.json").exists() else {}
    if screened.get("status") != SCREEN_PASS or not (policy_dir / "forecast.json").exists():
        raise ValueError("the calibration screen did not pass; the hold-out stays unread")
    policy, _, _, _ = load_policy(policy_dir)
    plan, m1_plan = verify(plan_path)
    directory = plan_path.parent
    audit_record = _audit(directory)
    if json.loads((directory / "runner_contract.json").read_text()) != _contract(plan_path):
        raise ValueError("runner changed since the outcomes were scored")
    looks = _looks(directory)
    files = {"plan": plan_path, "manifest": Path(m1_plan["holdout"]["manifest"]["path"]),
             "labels": Path(m1_plan["holdout"]["labels"]["path"]), "audit": directory / "audit.json",
             "audit_csv": directory / "audit.csv", "costs": directory / "costs.json",
             "recogniser_table": directory / "recogniser_table.csv", "looks_record": directory / "looks.json",
             "validation_ledger": directory / "validation_ledger.csv",
             "development_ledger": directory / "development_ledger.csv",
             "calibration_ledger": directory / "calibration_ledger.csv",
             "runner_contract": directory / "runner_contract.json",
             "policy": policy_dir / "policy.json", "policy_bundle": policy_dir / "policy.joblib",
             "recalibration": policy_dir / "recalibration.json", "selection": policy_dir / "selection.json",
             "development_bootstrap": policy_dir / "development_bootstrap.json", "review": policy_dir / "review.json",
             "screen": policy_dir / "screen.json", "forecast": policy_dir / "forecast.json",
             **{name: Path(entry["path"]) for name, entry in looks.items()},
             **{name: Path(entry["path"]) for name, entry in plan["bindings"].items() if name != "spec"},
             **{f"cutpaste_{c}_{i}": Path(r["path"]) for c, rows in plan["synthetic"].items()
                for i, r in enumerate(rows)}}
    if sha256_file(files["calibration_ledger"]) != review["calibration_ledger_sha256"] \
            or sha256_file(files["review"]) != screened["review_sha256"]:
        raise ValueError("calibration ledger or review changed after the screen")
    excluded = set(audit_record["excluded"])
    sources = sorted(h for h in m1_plan["reserved_confirmation_hashes"] if h not in excluded)
    if len(sources) != audit_record["holdout_sources"]:
        raise ValueError("the hold-out differs from the audit's")
    data = {"schema": SEAL_SCHEMA, "files": {k: {"path": str(Path(p).resolve()), "sha256": sha256_file(Path(p))}
                                             for k, p in files.items()},
            "implementation_sha256": _implementation(), "source_hashes": sources,
            "holdout_mix": float(audit_record["holdout_mix"]), "min_sources": g1.MIN_SOURCES,
            "table": policy["table"], "cascade": policy["cascade"], "review_threshold": review["threshold"],
            "scope": "mpdd_holdout_not_other_datasets", "confirmation_evaluated": False, "ppo_authorized": False,
            "deployment_authorized": False}
    atomic_write_json(output, data)
    return data


def load_seal(path=None):
    from activevision.artifacts import sha256_file
    data = json.loads((path or SEAL).read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("not an MPDD g5 seal")
    for name, entry in data["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if _implementation() != data["implementation_sha256"]:
        raise ValueError("implementation changed after sealing")
    return data


def earlier_attempts(registries=None):
    """Hold-out attempts recorded by m1 or by MPDD g5 itself; MPDD g5 can only be the first and only read of MPDD's
    hold-out. Each registry is looked for under the repository root and under the working directory."""
    found = set()
    for registry in registries or (*EARLIER_REGISTRIES, REGISTRY):
        for base in {(ROOT / registry).resolve(), Path(registry).resolve()}:
            found.update(str(p) for p in base.glob("attempt-*.json"))
    return sorted(found)


def confirm(seal_path=None, output=None, registry=None, authorize=False, registries=None):
    if not authorize:
        raise ValueError("the one confirmation requires --authorize-confirmation")
    if earlier_attempts(registries):
        raise ValueError("m1 or MPDD g5 recorded a hold-out attempt; MPDD g5 cannot be the first read")
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.decision.confirmation_attempts import reserve_attempt
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.selective import SelectiveThreshold
    from activevision.decision.selective_exact import evaluate_threshold
    from activevision.experiments.run_liveness import run_heartbeat

    seal_path, output, registry = seal_path or SEAL, output or CONFIRMATION, registry or REGISTRY
    data = load_seal(seal_path)
    if output.exists():
        raise FileExistsError("the MPDD g5 confirmation runs once")
    plan_path = Path(data["files"]["plan"]["path"])
    policy_dir = Path(data["files"]["policy"]["path"]).parent
    policy, bundle, maps, fusion = load_policy(policy_dir)
    review = json.loads((policy_dir / "review.json").read_text())
    protocol = load_voi_protocol(Path(data["files"]["protocol"]["path"]))
    attempt = {"sources": data["source_hashes"], "model_hash": data["files"]["policy_bundle"]["sha256"],
               "protocol_hash": data["files"]["protocol"]["sha256"], "seal_hash": sha256_file(seal_path)}
    output.mkdir(parents=True)
    with run_heartbeat(output):
        reserve_attempt(registry, **attempt, stage="generation")  # before any hold-out image is opened
        _, _, config = _runtime(plan_path)
        manifest = pd.read_csv(data["files"]["manifest"]["path"])
        manifest = manifest[manifest.source_sha256.isin(set(data["source_hashes"]))]
        labels = pd.read_csv(data["files"]["labels"]["path"]).set_index("source_sha256")
        if set(manifest.source_sha256) != set(data["source_hashes"]):
            raise ValueError("manifest does not match the sealed hold-out")

        def sources_for(category):
            part = manifest[manifest.category == category]
            return [{"path": r.path, "source_sha256": r.source_sha256,
                     "label": int(labels.loc[r.source_sha256, "label"])} for r in part.itertuples()]
        raw = _score_split(plan_path, config, "holdout", sources_for, output)
        atomic_write_csv(output / "holdout_ledger.csv", raw)
        event = reserve_attempt(registry, **attempt, stage="evaluation")
        w = g5.prepare(raw, maps, fusion)
        g3.check_recogniser(bundle["policy"].model, w)
        costs_now, mix = policy["costs"], data["holdout_mix"]
        applied, cascade = bundle["policy"].apply(w, costs_now), bundle["cascade"].apply(w, costs_now)
        metrics = g5.evaluate(w, applied, cascade, costs_now, mix)
        folds = {c: float(bundle["folds"][c].apply(w[w.category == c], costs_now).utility.mean()) for c in CATEGORIES}
        risk = {"supported": True, **evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                                        applied.final_correct.to_numpy(),
                                                        1 - applied.final_conf.to_numpy())}
        result = {"schema": "mpdd_g5_result_v1", "seal_sha256": attempt["seal_hash"],
                  **verdict(metrics, folds, risk, protocol.go_no_go, data["min_sources"]),
                  "metrics": metrics, "category_folds": folds, "risk": risk,
                  "report_only_escape_rate": escape_rate(applied, review["threshold"]),
                  "bootstrap": g1.bootstrap(applied, cascade), "attempt": event, "evaluation_context": event["context"],
                  "ledger_sha256": sha256_file(output / "holdout_ledger.csv"),
                  "policy_refitted": False, "thresholds_retuned": False}
        atomic_write_csv(output / "applied.csv", applied)
        atomic_write_json(output / "result.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("plan", "audit", "costs", "train", "run", "fit", "calibrate", "screen", "seal"):
        sub.add_parser(name)
    s = sub.add_parser("confirm")
    s.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    stages = {"audit": audit, "costs": costs, "train": train, "run": run, "fit": fit, "calibrate": calibrate,
              "screen": screen}
    if args.stage == "plan":
        result = {k: v for k, v in write_plan().items() if k not in ("synthetic", "bindings")}
    elif args.stage in stages:
        result = stages[args.stage]()
    elif args.stage == "seal":
        result = {k: v for k, v in seal().items() if k not in ("source_hashes", "files")}
    else:
        result = confirm(authorize=args.authorize_confirmation)
    print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    # Run the package module's main, so anything pickled refers to activevision.experiments.mpdd_g5, not __main__.
    from activevision.experiments import mpdd_g5 as _package

    raise SystemExit(_package.main())
