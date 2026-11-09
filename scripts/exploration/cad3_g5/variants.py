"""Exploration for g5, report-only: g4's policy with fused learned looks on the menu. Validation and development pools
only (g4's frozen-runner ledgers); never calibration or the hold-out.

A fused look ``task2_f{w}`` lets the task2-restored 128 px look vote with the unrestored one (STOP's look):
logit-weighted, then shifted per category on validation as g3 recalibrates a look (fusion_probe.py). Its second look
in mode ``same`` is task2's restored capture. Price: task2 plus one more 128 px pass (STOP's look is free, the restored
look is not). In this sketch a fused look's 512 px columns carry no price, so the oracle can reach task2's 512 px look
without paying the restorer (headroom is slightly optimistic; the restoration and fold checks are unaffected).

Variants, each judged by g1's development rules with g4's measured gate price, plus a source bootstrap at the
hold-out's size (100 normal + 50 anomalous per category, 4,000 draws) of harm reduction and the seven folds jointly:
- ``g4``: g4's menu and table rule (reproduces g4's development record);
- ``forced_f{w}``: g4's table with lowlight sent to the fused look (no fitting);
- ``menu_f{w}_l{lam}``: fused look on the menu; each table entry maximises the trimmed mean of utility minus
  lam x first-look harm on restored states.

Usage: py -3.14 -I scripts/exploration/cad3_g5/variants.py <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g4 as g4

BASE = g3.RESTORATIONS
DRAWS, SEED = 4000, 20261110


def fused_name(weight):
    return f"task2_f{int(round(weight * 10))}"


def add_fused(w, validation, weight, mix=1 / 3):
    """Fused look columns at 128 px; 512 px columns are task2's (mode ``same`` sees task2's restored capture)."""
    name = fused_name(weight)

    def z(frame):
        return weight * g3.logit(frame[f"task2@{g3.LOOK}|prob"]) + (1 - weight) * g3.logit(frame[f"none@{g3.LOOK}|prob"])
    zv = z(validation)
    shifts = {c: g3.fit_shift(1 / (1 + np.exp(-zv[validation.category == c])), validation.label[validation.category == c],
                              mix) for c in g4.CATEGORIES}
    w = w.copy()
    q = 1 / (1 + np.exp(-(z(w) - w.category.map(shifts).to_numpy(float))))
    pred = (q >= .5).astype(int)
    w[f"{name}@{g3.LOOK}|prob"], w[f"{name}@{g3.LOOK}|pred"] = q, pred
    w[f"{name}@{g3.LOOK}|correct"] = (pred == w.label.to_numpy(int)).astype(int)
    w[f"{name}@{g3.LOOK}|conf"] = np.maximum(q, 1 - q)
    for field in ("prob", "pred", "correct", "conf"):
        w[f"{name}@{g3.SECOND}|{field}"] = w[f"task2@{g3.SECOND}|{field}"]
    return w


def priced(costs, names):
    costs = json.loads(json.dumps(costs))
    for name in names:
        costs["restoration"][f"{name}@{g3.LOOK}"] = costs["restoration"][f"task2@{g3.LOOK}"] + 1.
        costs["restoration"][f"{name}@{g3.SECOND}"] = 0.  # the capture is already restored (see the docstring)
    return costs


class Penalised(g3.TablePolicy):
    LAM = 0.

    @classmethod
    def fit(cls, w, model, costs_now):
        keys = model.predict(g3.gate.matrix(w))
        stop = w[f"none@{g3.LOOK}|correct"].to_numpy(int)
        table = {}
        for key in sorted(set(keys)):
            part, s = w[keys == key], stop[keys == key]
            groups = part.category.to_numpy()
            best = None
            for r, mode, tau in g3.candidates():
                o = g3.outcomes(part, r, mode, tau, costs_now)
                harmed = (r != "none") * ((s == 1) & (o.first_correct.to_numpy() == 0))
                value = g3.trimmed_mean(pd.Series(o.utility.to_numpy() - cls.LAM * harmed).groupby(groups).mean().to_numpy())
                if best is None or value > best[0] + 1e-12:
                    best = (value, (r, mode, tau))
            table[str(key)] = best[1]
        return cls(model, table, costs_now["gate"])


class Forced(g3.TablePolicy):
    TABLE = {}

    @classmethod
    def fit(cls, w, model, costs_now):
        return cls(model, cls.TABLE, costs_now["gate"])


def bootstrap(w, oof, folds, rng):
    """Joint hold-out-size bootstrap of harm reduction (out-of-fold policy) and the seven category folds."""
    stop, first = oof.stop_correct.to_numpy(int), oof.first_correct.to_numpy(int)
    restored = oof.restoration.to_numpy() != "none"
    cand = sum(((stop == 1) & (w[f"{r}@{g3.LOOK}|correct"].to_numpy(int) == 0)).astype(int) for r in g3.RESTORATIONS[1:])
    s = pd.DataFrame({"source": w.source_sha256, "category": w.category, "label": w.label, "states": 1,
                      "restored": restored.astype(int), "harmed": (restored & (stop == 1) & (first == 0)).astype(int),
                      "cand": cand, "fold": folds}).groupby(["source", "category", "label"], as_index=False).sum()
    k = len(g3.RESTORATIONS) - 1
    groups = {(c, y): part.index.to_numpy() for (c, y), part in s.groupby(["category", "label"])}
    hr_ok, folds_ok, both = [], [], []
    for _ in range(DRAWS):
        d = s.loc[np.concatenate([rng.choice(ix, 100 if y == 0 else 50) for (c, y), ix in groups.items()])]
        hr = 1 - (d.harmed.sum() / d.restored.sum()) / (d.cand.sum() / (k * d.states.sum()))
        f = (d.groupby("category").fold.sum() / d.groupby("category").states.sum()).min()
        hr_ok.append(hr >= .25)
        folds_ok.append(f >= .01)
        both.append(hr >= .25 and f >= .01)
    return {"p_harm_reduction": float(np.mean(hr_ok)), "p_all_folds": float(np.mean(folds_ok)),
            "p_both": float(np.mean(both))}


def judge(w, model, costs, policy_cls, rng):
    g3.TablePolicy = policy_cls  # development_record and its helpers fit g3.TablePolicy
    try:
        record = g3.development_record(w, model, costs, 1 / 3)
        oof = g3.out_of_fold(w, model, costs)["policy"]
        fold = pd.concat([policy_cls.fit(w[w.category != c], model, costs).apply(w[w.category == c], costs)
                          for c in g4.CATEGORIES]).set_index("state_id").loc[w.state_id.to_numpy()].utility.to_numpy()
        table = policy_cls.fit(w, model, costs).table
    finally:
        g3.TablePolicy = BASE_POLICY
    keep = ("gain_over_stop", "gain_over_cascade_at_mix", "harm_at_half_anomalous", "restoration_rate",
            "restoration_harm_reduction", "baseline_restoration_harmful_rate", "selected_restoration_harmful_rate",
            "min_restorations_per_category", "sequential_oracle_gain", "failed")
    row = {k: record[k] for k in keep}
    row.update({"loco": record["loco_gain_over_stop"], "min_loco": min(record["loco_gain_over_stop"].values()),
                "deployment": [(h.get("evaluation_coverage"), h.get("evaluation_selective_risk"))
                               for h in record["deployment_feasibility"]["halves"]],
                "table": table, **bootstrap(w, oof, fold, rng)})
    return row


BASE_POLICY = g3.TablePolicy


def main(out):
    maps = json.loads((g4.POLICY / "recalibration.json").read_text())["maps"]
    validation = g3.recalibrated(pd.read_csv(g4.OUTPUT / "validation_ledger.csv"), maps)
    w0 = g3.recalibrated(pd.read_csv(g4.OUTPUT / "development_ledger.csv"), maps)
    model, costs0 = g4.recogniser(), g4.prices()
    rng = np.random.default_rng(SEED)
    report = {"gate_price": costs0["gate"]}
    g4_table = {"blur": ("classical:unsharp", "none", .5), "clean": ("none", "none", .8), "lowlight": ("task2", "none", .5)}
    runs = [("g4", BASE, w0, costs0, BASE_POLICY)]
    for weight in (.5, .7):
        name = fused_name(weight)
        w = add_fused(w0, validation, weight)
        costs = priced(costs0, [name])
        forced = type(f"Forced_{name}", (Forced,), {"TABLE": {**g4_table, "lowlight": (name, "none", .5)}})
        runs.append((f"forced_{name}", (*BASE, name), w, costs, forced))
        for lam in (0., .5, 1., 2.):
            runs.append((f"menu_{name}_l{lam}", (*BASE, name), w, costs,
                         type(f"Penalised_{name}_{lam}", (Penalised,), {"LAM": lam})))
    for label, menu, w, costs, cls in runs:
        g3.RESTORATIONS = menu
        try:
            row = judge(w, model, costs, cls, rng)
        finally:
            g3.RESTORATIONS = BASE
        report[label] = row
        print(label, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                      if k in ("gain_over_cascade_at_mix", "restoration_harm_reduction", "min_loco", "failed",
                               "p_harm_reduction", "p_all_folds", "p_both", "restoration_rate")},
              {k: tuple(v) for k, v in row["table"].items()}, flush=True)
    with open(out, "w", newline="\n") as handle:
        handle.write(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
