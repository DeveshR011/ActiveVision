"""Exploration for g4, report-only, development and validation pools only.

Second-look fusion: when the policy re-inspects, the final decision is the sign of a * z_first + (1 - a) * z_second,
where z is a look's recalibrated logit (logit p - shift, so 0 is each look's decision threshold), instead of the
second look alone. a = 0 is g3. Costs are unchanged (the first look is already paid). The cascade fuses the same
way, so the comparison stays fair. Reports category folds (fit on six, score the seventh), as g3's rules do.

Usage: py -3.14 -I scripts/exploration/cad3_g4/fusion.py <out.json> <a> [<a> ...]
"""
import json
import sys

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g3 as g3

ORIGINAL = g3.outcomes


def zcol(w, maps_shift, r, size):
    return g3.logit(w[f"{r}@{size}|clean"].to_numpy(float)) - w[f"_shift|{r}@{size}"].to_numpy(float)


def with_logits(w, maps):
    w = w.copy()
    for r in g3.RESTORATIONS:
        for s in g3.SIZES:
            key = f"{r}@{s}"
            w[f"_z|{key}"] = g3.logit(w[f"{key}|clean"].to_numpy(float)) - w.category.map({c: maps[c][key] for c in maps}).to_numpy(float)
    return w


def fused_outcomes(a):
    def outcomes(w, restoration, mode, tau, costs_now, gate_price=0., cost_weight=g3.COST_WEIGHT):
        out = ORIGINAL(w, restoration, mode, tau, costs_now, gate_price, cost_weight)
        if a == 0:
            return out
        n = len(w)
        rf = g3._broadcast(restoration, n)
        rs = np.where(g3._broadcast(mode, n) == "same", rf, "none").astype(object)
        z1 = g3.pick(w, rf, g3.LOOK, "_zz") if False else _pick_z(w, rf, g3.LOOK)
        z2 = _pick_z(w, rs, g3.SECOND)
        z = a * z1 + (1 - a) * z2
        y = w.label.to_numpy(int)
        fused_correct = ((z >= 0).astype(int) == y).astype(int)
        q = 1 / (1 + np.exp(-z))
        re = out.reinspect.to_numpy()
        out["final_correct"] = np.where(re, fused_correct, out.first_correct.to_numpy()).astype(int)
        out["final_conf"] = np.where(re, np.maximum(q, 1 - q), out.final_conf.to_numpy())
        out["utility"] = out.final_correct - out.stop_correct - cost_weight * out.cost
        out["harm"] = ((out.stop_correct == 1) & (out.final_correct == 0)).astype(int)
        return out
    return outcomes


def _pick_z(w, restoration, size):
    out = np.empty(len(w))
    for r in g3.RESTORATIONS:
        m = restoration == r
        if m.any():
            out[m] = w[f"_z|{r}@{size}"].to_numpy(float)[m]
    return out


def main(out, weights):
    maps = json.loads(open("outputs/cad3_g3_policy/recalibration.json").read())["maps"]
    dev = with_logits(g3.recalibrated(pd.read_csv("outputs/cad3_g3/development_ledger.csv"), maps), maps)
    costs, model = g3.prices(), g3.recogniser()
    report = {}
    for a in weights:
        g3.outcomes = fused_outcomes(a)
        folds, over_cascade = {}, {}
        for c in g3.CATEGORIES:
            inside, others = dev[dev.category == c], dev[dev.category != c]
            policy = g3.TablePolicy.fit(others, model, costs).apply(inside, costs)
            cascade = g3.Fixed.fit(others, costs).apply(inside, costs)
            folds[c], over_cascade[c] = float(policy.utility.mean()), float(policy.utility.mean() - cascade.utility.mean())
        final = g3.TablePolicy.fit(dev, model, costs)
        report[str(a)] = {"folds": folds, "fold_over_cascade": over_cascade, "min_fold": min(folds.values()),
                          "mean_fold": float(np.mean(list(folds.values()))), "table": final.table}
        print(f"a={a}: min fold {min(folds.values()):.4f}, mean {np.mean(list(folds.values())):.4f}",
              {k[:10]: round(v, 4) for k, v in folds.items()}, "| over cascade",
              {k[:10]: round(v, 4) for k, v in over_cascade.items()}, flush=True)
    g3.outcomes = ORIGINAL
    with open(out, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], [float(a) for a in sys.argv[2:]])
