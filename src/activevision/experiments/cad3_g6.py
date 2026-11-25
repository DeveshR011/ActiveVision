"""3CAD g6: g5 with a review step that weighs a missed defect above a false alarm.

Spec: docs/superpowers/specs/2026-11-17-cad3-g6-design.md (pre-registered 2026-11-18, commit 61b5687). g6 keeps g5's
confirmed policy entirely: the table, ``task2_fused``, the looks, the recalibration and the prices, bound by hash through
g5's seal. Nothing is refitted or rescored. Only the review step changes. A NORMAL call is automatic only if its
uncertainty (1 - confidence) is at most ``t_N``, an ANOMALOUS call only if it is at most ``t_A``.

Section A's rule, on g4's calibration ledger (the one g5's review threshold was fitted on), with the review threshold's
own grid (0.01 to 0.50) and one-sided Clopper-Pearson bounds at delta 0.05:

1. ``t_N`` is the largest grid value whose bound on escapes / anomalous captures stays at or below the escape target,
   0.10. An escape is an anomalous capture passed automatically as NORMAL.
2. Then, with ``t_N`` fixed, ``t_A`` is the largest grid value whose bound on the error rate of all automatic decisions
   stays at or below g5's review target, 0.085.

Each scan runs from the strictest threshold upward and stops at the first bound above its target, as the review
threshold's own fit does (fixed-sequence testing) and as the g6 exploration did. Escapes only grow with ``t_N`` over a
fixed count of anomalous captures, so ``t_N`` is also the largest passing value outright; for ``t_A`` the largest
passing value anywhere on the grid is recorded beside it, report-only. If no ``t_N`` meets the target, calibration fails
and g6 stops. The spec does not say what happens when ``t_N`` exists and no ``t_A`` does; g6 then stops too, since its
review step would be undefined.

Stages:

- ``plan``: verify g5's seal and bind every file of it g6 uses, before anything is fitted;
- ``fit``: the two thresholds on the calibration ledger; g5's own threshold must reproduce its review record there;
- ``seal``: bind everything the confirmation will use, before any confirmation data exists.

g6 has no confirmation stage yet. Its confirmation data (spec section E) does not exist, and it can never be the 3CAD
hold-out, which g5 read. g6 opens no hold-out image, ledger or outcome. Like every g4 and g5 stage, it re-hashes the
bytes of the hold-out manifest and labels files that g1's plan binds, and parses neither.

Usage, from the repository root (where ``outputs/`` lives): ``py -3.14 -I -m activevision.experiments.cad3_g6 plan``,
then ``fit``, then ``seal``.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from activevision.decision.selective_exact import THRESHOLD_GRID, clopper_pearson_upper
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g4 as g4
from activevision.experiments import cad3_g5 as g5

ROOT = g5.ROOT
VARIANT = "cad3_g6"
G5_SEAL = g5.SEAL
OUTPUT = Path("outputs/cad3_g6")
POLICY = Path("outputs/cad3_g6_policy")
SEAL = Path("outputs/cad3_g6_seal.json")
SPEC = Path("docs/superpowers/specs/2026-11-17-cad3-g6-design.md")
PRE_REGISTRATION_COMMIT = "61b5687"
PROVENANCE = Path("scripts/exploration/cad3_g6")
ESCAPE_TARGET = .10  # e*, the owner's decision 2 (2026-11-18)
REVIEW_TARGET, DELTA = g5.REVIEW_TARGET, g5.DELTA  # g5's review target (0.085) and its one-sided delta (0.05)
GRID = THRESHOLD_GRID  # the review threshold's own grid, 0.01 to 0.50
HOLDOUT_FILES = ("manifest", "labels", "record")  # g5's 3CAD hold-out; g6 cannot be confirmed on it
CONFIRMATION_MINIMUM = {"sources": g1.MIN_SOURCES, "anomalous_sources_per_category": 30,
                        "mix": "a third each clean, low light and blur, severities 3 to 5 by hash, applied by g1's code",
                        "labels": "a person's or the dataset's label for every capture, not only the reviewed ones"}
PASS, FAIL = "CALIBRATION_PASS", "CALIBRATION_FAIL"
PLAN_SCHEMA, POLICY_SCHEMA, SEAL_SCHEMA = "cad3_g6_plan_v1", "cad3_g6_policy_v1", "cad3_g6_seal_v1"


# --- the review step -------------------------------------------------------------------------

def _arrays(y, pred, u):
    y, pred, u = np.asarray(y), np.asarray(pred), np.asarray(u, dtype=float)
    if y.ndim != 1 or not len(y) == len(pred) == len(u):
        raise ValueError("labels, calls and uncertainties must be one value per capture")
    if not set(np.unique(y)) <= {0, 1} or not set(np.unique(pred)) <= {0, 1}:
        raise ValueError("labels and calls must be 0 (NORMAL) or 1 (ANOMALOUS)")
    if np.isnan(u).any():
        raise ValueError("an uncertainty is missing")
    return y.astype(int), pred.astype(int), u


def calls(applied):
    """Labels, g5's calls (1 = ANOMALOUS) and their uncertainty (1 - confidence), from g5's applied outcomes."""
    y = applied.label.to_numpy(int)
    pred = np.where(applied.final_correct.to_numpy(int) == 1, y, 1 - y)
    return y, pred, 1 - applied.final_conf.to_numpy(float)


def automatic(pred, u, t_normal, t_anomalous):
    """Which calls are decided without a person: NORMAL at uncertainty <= t_N, ANOMALOUS at <= t_A."""
    pred, u = np.asarray(pred), np.asarray(u, dtype=float)
    return np.where(pred == 0, u <= t_normal, u <= t_anomalous)


def measures(y, pred, u, t_normal, t_anomalous):
    """Counts and rates of the review step: coverage, automatic error rate and the escape rate (escapes / anomalous
    captures), with the exploration's two report-only miss and false-alarm rates."""
    y, pred, u = _arrays(y, pred, u)
    auto = automatic(pred, u, t_normal, t_anomalous)
    wrong, escapes = auto & (pred != y), auto & (y == 1) & (pred == 0)
    auto_anomalous, auto_normal = auto & (y == 1), auto & (y == 0)
    return {"states": int(len(y)), "anomalous": int(y.sum()), "automatic": int(auto.sum()), "errors": int(wrong.sum()),
            "escapes": int(escapes.sum()), "coverage": float(auto.mean()),
            "automatic_error_rate": float(wrong.sum() / auto.sum()) if auto.any() else None,
            "escape_rate": float(escapes.sum() / y.sum()) if y.any() else None,
            "missed_among_automatic_anomalous": float(escapes.sum() / auto_anomalous.sum())
            if auto_anomalous.any() else None,
            "false_alarm_among_automatic_normal_parts": float((auto_normal & (pred == 1)).sum() / auto_normal.sum())
            if auto_normal.any() else None}


def fit_thresholds(y, pred, u, escape_target=ESCAPE_TARGET, review_target=REVIEW_TARGET, delta=DELTA, grid=GRID):
    """Section A's rule: ``t_N`` first, then ``t_A`` with ``t_N`` fixed; every bound tested is returned, in order.

    A ``t_A`` grid point at which nothing at all is automatic has no error rate to bound, and is skipped before testing,
    as the review threshold's own fit skips points with too few accepted states; it uses only calls and scores.
    """
    y, pred, u = _arrays(y, pred, u)
    grid = tuple(float(t) for t in grid)
    if not grid or list(grid) != sorted(set(grid)):
        raise ValueError("grid must be strictly increasing")
    anomalous = int(y.sum())
    if anomalous == 0:
        raise ValueError("no anomalous captures to bound the escape rate on")
    result = {"t_normal": None, "t_anomalous": None, "escape_target": escape_target, "review_target": review_target,
              "delta": delta, "grid": list(grid), "tested_normal": [], "tested_anomalous": [],
              "report_only_largest_passing_t_anomalous": None}

    escaped = (pred == 0) & (y == 1)
    for t in grid:
        escapes = int((escaped & (u <= t)).sum())
        upper = clopper_pearson_upper(escapes, anomalous, delta)
        result["tested_normal"].append({"threshold": t, "escapes": escapes, "anomalous": anomalous,
                                        "escape_upper_bound": upper})
        if upper > escape_target:
            break
        result["t_normal"] = t
    if result["t_normal"] is None:
        return {**result, "status": FAIL, "reason": "no t_N meets the escape target; calibration failed, g6 stops"}

    wrong = pred != y
    bounds = []
    for t in grid:
        auto = automatic(pred, u, result["t_normal"], t)
        n = int(auto.sum())
        if n:
            errors = int((auto & wrong).sum())
            bounds.append({"threshold": t, "automatic": n, "errors": errors,
                           "risk_upper_bound": clopper_pearson_upper(errors, n, delta)})
    for entry in bounds:
        result["tested_anomalous"].append(entry)
        if entry["risk_upper_bound"] > review_target:
            break
        result["t_anomalous"] = entry["threshold"]
    passing = [b["threshold"] for b in bounds if b["risk_upper_bound"] <= review_target]
    result["report_only_largest_passing_t_anomalous"] = max(passing) if passing else None
    if result["t_anomalous"] is None:
        return {**result, "status": FAIL, "reason": "t_N met the escape target, but no t_A meets the review target; "
                                                    "the review step is undefined, g6 stops"}
    return {**result, "status": PASS}


# --- plan ----------------------------------------------------------------------------------------

def _provenance():
    from activevision.artifacts import sha256_file
    return {p.name: sha256_file(p) for p in sorted((ROOT / PROVENANCE).glob("*.py"))}


def _implementation():
    from activevision.artifacts import sha256_file
    return {**g5._implementation(), "g6": sha256_file(Path(__file__))}


def write_plan(output=None, g5_seal=None):
    """Verify g5's seal and bind every file of it g6 uses (all but the 3CAD hold-out's), before anything is fitted."""
    from activevision.artifacts import atomic_write_json, sha256_file
    output, g5_seal = Path(output or OUTPUT), Path(g5_seal or G5_SEAL)
    if (output / "plan.json").exists():
        raise FileExistsError("the g6 plan is frozen once")
    sealed = g5.load_seal(g5_seal)
    files = {"g5_seal": g5_seal, **{f"g5_{name}": Path(entry["path"]) for name, entry in sealed["files"].items()
                                    if name not in HOLDOUT_FILES}, "spec": SPEC}
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing[:4]}")
    output.mkdir(parents=True, exist_ok=True)
    plan = {"schema": PLAN_SCHEMA, "experiment_variant": VARIANT, "frozen_at": datetime.now(timezone.utc).isoformat(),
            "pre_registration_commit": PRE_REGISTRATION_COMMIT,
            "bindings": {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in files.items()},
            "provenance": _provenance(),
            "keeps": "g5's sealed policy: table, task2_fused, looks, recalibration and prices; nothing is refitted or "
                     "rescored",
            "changes": "the review step only: NORMAL calls automatic at uncertainty <= t_N, ANOMALOUS at <= t_A",
            "rule": "on g4's calibration ledger, fixed-sequence from the strictest grid value: t_N the largest whose "
                    "one-sided Clopper-Pearson bound on escapes / anomalous captures is <= escape_target; then, t_N "
                    "fixed, t_A the largest whose bound on the automatic error rate is <= review_target; no t_N "
                    "(or no t_A) stops g6",
            "escape_target": ESCAPE_TARGET, "review_target": REVIEW_TARGET, "delta": DELTA, "grid": list(GRID),
            "g5_review_threshold": sealed["review_threshold"]["threshold"],
            "confirmation": "not the 3CAD hold-out, which g5 read: production captures labelled by people, or new "
                            "3CAD data from its authors (spec section E, owner decision 3), once only",
            "confirmation_minimum": CONFIRMATION_MINIMUM}
    atomic_write_json(output / "plan.json", plan)
    atomic_write_json(output / "status.json", {"status": "G6_PLANNED", "confirmation_evaluated": False})
    return plan


def verify(plan_path):
    """The g6 plan's bindings and provenance hold, and so does g5's seal; returns the plan and g5's seal."""
    from activevision.artifacts import sha256_file
    plan = json.loads(Path(plan_path).read_text())
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("not a g6 plan")
    for name, entry in plan["bindings"].items():
        if name == "spec":
            continue  # later dated notes may be added; the pre-registration commit is recorded
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"bound {name} changed")
    if _provenance() != plan["provenance"]:
        raise ValueError("exploration provenance scripts changed")
    return plan, g5.load_seal(Path(plan["bindings"]["g5_seal"]["path"]))


# --- fit -------------------------------------------------------------------------------------------

def fit(plan_path=None, output=None):
    """The two thresholds on g4's calibration ledger under g5's sealed policy; writes ``policy.json`` either way."""
    from activevision.artifacts import atomic_write_json, sha256_file
    plan_path, output = Path(plan_path or OUTPUT / "plan.json"), Path(output or POLICY)
    if (output / "policy.json").exists():
        raise FileExistsError("the g6 thresholds are fitted once")
    plan, sealed = verify(plan_path)
    g5_policy_dir = Path(sealed["files"]["policy"]["path"]).parent
    g5_policy, bundle, maps, shifts = g5.load_policy(g5_policy_dir)
    g5_review = json.loads((g5_policy_dir / "review.json").read_text())
    ledger = Path(sealed["files"]["calibration_ledger"]["path"])
    if sha256_file(ledger) != g5_review["calibration_ledger_sha256"]:
        raise ValueError("not the calibration ledger g5's review threshold was fitted on")
    _, _, raw = g5._ready(Path(sealed["files"]["plan"]["path"]), "calibration")
    w = g5.prepare(raw, maps, shifts)
    g3.check_recogniser(bundle["policy"].model, w)
    applied = bundle["policy"].apply(w, g5_policy["costs"])
    y, pred, u = calls(applied)

    g5_threshold = sealed["review_threshold"]
    one = measures(y, pred, u, g5_threshold["threshold"], g5_threshold["threshold"])
    if one["automatic"] != g5_threshold["accepted"] or \
            one["errors"] != round(g5_threshold["empirical_risk"] * g5_threshold["accepted"]):
        raise ValueError("g5's review threshold does not reproduce its review record on this ledger")

    fitted = fit_thresholds(y, pred, u)
    record = {"schema": POLICY_SCHEMA, **fitted,
              "calibration": {"ledger_sha256": sha256_file(ledger), "states": int(len(y)),
                              "sources": int(applied.source_sha256.nunique()), "anomalous": int(y.sum()),
                              "normal": int((y == 0).sum()), "called_normal": int((pred == 0).sum()),
                              "called_anomalous": int((pred == 1).sum())},
              "g5_review_threshold": g5_threshold["threshold"],
              "report_only_in_sample": {
                  "g5_one_threshold": one,
                  "g6": measures(y, pred, u, fitted["t_normal"], fitted["t_anomalous"])
                  if fitted["status"] == PASS else None},
              "plan_sha256": sha256_file(plan_path), "g5_seal_sha256": plan["bindings"]["g5_seal"]["sha256"],
              "g5_policy_sha256": sealed["files"]["policy"]["sha256"],
              "g5_policy_bundle_sha256": sealed["files"]["policy_bundle"]["sha256"],
              "policy_refitted": False, "rescored": False, "holdout_rows_used": 0, "confirmation_evaluated": False}
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "policy.json", record)
    return record


# --- seal ------------------------------------------------------------------------------------------

def seal(plan_path=None, policy_dir=None, output=None):
    """Bind everything g6's confirmation will use; refuses unless calibration passed."""
    from activevision.artifacts import atomic_write_json, sha256_file
    plan_path, policy_dir = Path(plan_path or OUTPUT / "plan.json"), Path(policy_dir or POLICY)
    output = Path(output or SEAL)
    if output.exists():
        raise FileExistsError("the g6 seal is written once")
    fitted = json.loads((policy_dir / "policy.json").read_text())
    if fitted.get("status") != PASS:
        raise ValueError("calibration failed; g6 stops and is not sealed")
    plan, sealed = verify(plan_path)
    if fitted.get("plan_sha256") != sha256_file(plan_path):
        raise ValueError("the g6 plan changed after the fit")
    files = {"plan": plan_path, "policy": policy_dir / "policy.json",
             **{name: Path(entry["path"]) for name, entry in plan["bindings"].items() if name != "spec"}}
    data = {"schema": SEAL_SCHEMA, "files": {k: {"path": str(Path(p).resolve()), "sha256": sha256_file(Path(p))}
                                             for k, p in files.items()},
            "implementation_sha256": _implementation(),
            "provenance": {"g4": g4._provenance(), "g5": g5._provenance(), "g6": _provenance()},
            "pre_registration_commit": PRE_REGISTRATION_COMMIT,
            "thresholds": {"t_normal": fitted["t_normal"], "t_anomalous": fitted["t_anomalous"]},
            "escape_target": ESCAPE_TARGET, "review_target": REVIEW_TARGET, "delta": DELTA,
            "g5_review_threshold": sealed["review_threshold"]["threshold"],
            "table": sealed["table"], "cascade": sealed["cascade"],
            "gate": "the frozen v5 gate's eleven checks (protocol go_no_go), unchanged, plus: escape rate on the "
                    "confirmation data <= escape_target",
            "confirmation_data": "new labelled 3CAD-like captures (spec section E): production captures labelled by "
                                 "people, or new 3CAD data from its authors; never the 3CAD hold-out, which g5 read",
            "confirmation_minimum": CONFIRMATION_MINIMUM,
            "scope": "the seven 3CAD part types; synthetic low light and blur unless the new data is real",
            "confirmation_evaluated": False, "deployment_authorized": False}
    atomic_write_json(output, data)
    return data


def load_seal(path=None):
    from activevision.artifacts import sha256_file
    data = json.loads(Path(path or SEAL).read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("not a g6 seal")
    for name, entry in data["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if _implementation() != data["implementation_sha256"] or \
            {"g4": g4._provenance(), "g5": g5._provenance(), "g6": _provenance()} != data["provenance"]:
        raise ValueError("implementation changed after sealing")
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("plan", "fit", "seal"):
        sub.add_parser(name)
    args = p.parse_args(argv)
    result = {"plan": write_plan, "fit": fit, "seal": seal}[args.stage]()
    print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
