"""Exploration for a g6 design, report-only: how far can a review step that treats NORMAL and ANOMALOUS calls apart
cut missed defects, while the frozen gate's deployment checks still hold?

g5's policy is kept exactly (table, fusion, looks, recalibration); only the review step changes. Each predicted class
gets its own uncertainty threshold: a NORMAL call goes to a person above t_N, an ANOMALOUS call above t_A. The escape
rate is the share of anomalous captures the policy passes automatically as NORMAL: the defects nobody looks at.

The rule a g6 runner would apply, fitted on one sample and judged on another:
  t_N: the largest grid threshold whose one-sided Clopper-Pearson bound (delta 0.05) on escapes / anomalous captures
       stays at or below the escape target;
  t_A: then the largest grid threshold whose bound on the error rate of all automatic decisions stays at or below
       g5's review target (0.085), with t_N fixed.
The grid is the review threshold's own (0.01 to 0.50). Here the rule is fitted on one half of the development sources
(split by hash) and judged on the other, both ways round; the half sizes are about a third of the hold-out's.

Development ledger only (g4's frozen-runner ledger, read through g5's own plan checks); never calibration or the
hold-out. Writes artifacts/exploration/g6_escape_tradeoff.json.

Usage, from the repository root: py -3.14 -I scripts/exploration/cad3_g6/escape_tradeoff.py
"""
import json

import numpy as np

from activevision.decision.selective_exact import THRESHOLD_GRID, clopper_pearson_upper
from activevision.experiments import cad3_g5 as g5

TARGETS = (.02, .03, .05, .075, .10)
DELTA = .05
OUT = g5.ROOT / "artifacts/exploration/g6_escape_tradeoff.json"


def measures(y, pred, u, t_normal, t_anomalous):
    """Coverage, automatic error rate, escape rate and the 3CAD-style miss rate under two thresholds."""
    automated = np.where(pred == 0, u <= t_normal, u <= t_anomalous)
    wrong = automated & (pred != y)
    escapes = automated & (y == 1) & (pred == 0)
    return {"coverage": float(automated.mean()),
            "automatic_error_rate": float(wrong.sum() / automated.sum()) if automated.any() else None,
            "escape_rate": float(escapes.sum() / (y == 1).sum()),
            "missed_among_automatic_anomalous": float(escapes.sum() / (automated & (y == 1)).sum())
            if (automated & (y == 1)).any() else None,
            "false_alarm_among_automatic_normal_parts": float((automated & (y == 0) & (pred == 1)).sum()
                                                              / (automated & (y == 0)).sum())
            if (automated & (y == 0)).any() else None}


def fit(y, pred, u, target):
    """The two thresholds by the rule above; t_N is None when even the smallest threshold's bound is too high."""
    anomalous = int((y == 1).sum())
    t_normal = None
    for t in THRESHOLD_GRID:
        escapes = int(((pred == 0) & (y == 1) & (u <= t)).sum())
        if clopper_pearson_upper(escapes, anomalous, DELTA) > target:
            break
        t_normal = t
    if t_normal is None:
        return None, None
    t_anomalous = None
    for t in THRESHOLD_GRID:
        automated = np.where(pred == 0, u <= t_normal, u <= t)
        n = int(automated.sum())
        if clopper_pearson_upper(int((automated & (pred != y)).sum()), n, DELTA) > g5.REVIEW_TARGET:
            break
        t_anomalous = t
    return t_normal, t_anomalous


def main():
    policy, bundle, maps, shifts = g5.load_policy(g5.ROOT / g5.POLICY)
    _, _, raw = g5._ready(g5.ROOT / g5.OUTPUT / "plan.json", "development")
    w = g5.prepare(raw, maps, shifts)
    applied = bundle["policy"].apply(w, policy["costs"])
    y = applied.label.to_numpy(int)
    pred = np.where(applied.final_correct.to_numpy(int) == 1, y, 1 - y)
    u = 1 - applied.final_conf.to_numpy(float)
    review = json.loads((g5.ROOT / g5.POLICY / "review.json").read_text())["threshold"]["threshold"]
    half = np.array([int(h[-1], 16) % 2 for h in applied.source_sha256])

    record = {"scope": "exploration on g4's development ledger under g5's policy; report-only, fits nothing that is "
                       "kept", "states": int(len(y)), "sources": int(applied.source_sha256.nunique()),
              "anomalous_share": float(y.mean()), "g5_review_threshold": review,
              "g5_as_confirmed": measures(y, pred, u, review, review), "by_target": {}}
    for target in TARGETS:
        row = {"whole_development": dict(zip(("t_normal", "t_anomalous"), fit(y, pred, u, target)))}
        if row["whole_development"]["t_normal"] is not None:
            row["whole_development"].update(measures(y, pred, u, row["whole_development"]["t_normal"],
                                                     row["whole_development"]["t_anomalous"]))
        for name, train in (("fit_on_half_0_judged_on_half_1", 0), ("fit_on_half_1_judged_on_half_0", 1)):
            a, b = half == train, half != train
            t_normal, t_anomalous = fit(y[a], pred[a], u[a], target)
            row[name] = {"t_normal": t_normal, "t_anomalous": t_anomalous}
            if t_normal is not None:
                row[name].update(measures(y[b], pred[b], u[b], t_normal, t_anomalous))
        record["by_target"][str(target)] = row
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
