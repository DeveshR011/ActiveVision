"""Exploration for g5, report-only: the learned option's look fused with STOP's look only when it is unsure.
Validation and development pools only (g4's frozen-runner ledgers); never calibration or the hold-out.

Option ``task2_s{w}_{k}`` replaces plain task2 on the menu, so the menu keeps g4's six entries. It restores the
capture with task2 and takes the restored 128 px look. When that look's confidence is below kappa it also uses the
unrestored look, which costs one more 128 px pass, and decides by the fused look of fusion_probe.py at weight w. The
second look in mode ``same`` is task2's restored capture. The table is g4's rule (trimmed mean of utility); nothing
is forced. ``kappa = 1.01`` fuses every state. The extra pass is charged per state in the outcomes. In this sketch
the oracle and the restoration net-utility check price the option as task2 alone, so both are slightly optimistic.

Judged as variants.py judges: g1's development rules at g4's gate price, plus the joint hold-out-size bootstrap.

Usage: py -3.14 -I scripts/exploration/cad3_g5/selective.py <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import variants as v  # noqa: E402

from activevision.experiments import cad3_g3 as g3  # noqa: E402
from activevision.experiments import cad3_g4 as g4  # noqa: E402

ORIGINAL_OUTCOMES = g3.outcomes
SELECTIVE = set()


def name_of(weight, kappa):
    return f"task2_s{int(round(weight * 10))}_{int(round(kappa * 100))}"


def add_selective(w, validation, weight, kappa):
    fused = v.add_fused(w, validation, weight)
    f, name = v.fused_name(weight), name_of(weight, kappa)
    unsure = (w[f"task2@{g3.LOOK}|conf"].to_numpy() < kappa)
    out = w.copy()
    for field in ("prob", "pred", "correct", "conf"):
        out[f"{name}@{g3.LOOK}|{field}"] = np.where(unsure, fused[f"{f}@{g3.LOOK}|{field}"], w[f"task2@{g3.LOOK}|{field}"])
        out[f"{name}@{g3.SECOND}|{field}"] = w[f"task2@{g3.SECOND}|{field}"]
    out[f"{name}@{g3.LOOK}|extra"] = unsure.astype(float)
    return out


def outcomes(w, restoration, mode, tau, costs_now, gate_price=0., cost_weight=g3.COST_WEIGHT):
    o = ORIGINAL_OUTCOMES(w, restoration, mode, tau, costs_now, gate_price, cost_weight)
    rf = g3._broadcast(restoration, len(w))
    extra = np.zeros(len(w))
    for name in SELECTIVE:
        m = rf == name
        if m.any():
            extra[m] = w[f"{name}@{g3.LOOK}|extra"].to_numpy(float)[m]
    if extra.any():
        o["cost"] = o.cost.to_numpy() + extra
        o["utility"] = o.utility.to_numpy() - cost_weight * extra
    return o


def main(out):
    maps = json.loads((g4.POLICY / "recalibration.json").read_text())["maps"]
    validation = g3.recalibrated(pd.read_csv(g4.OUTPUT / "validation_ledger.csv"), maps)
    w0 = g3.recalibrated(pd.read_csv(g4.OUTPUT / "development_ledger.csv"), maps)
    model, costs0 = g4.recogniser(), g4.prices()
    rng = np.random.default_rng(v.SEED)
    report = {"gate_price": costs0["gate"]}
    g3.outcomes = outcomes
    try:
        for weight in (.5, .7):
            for kappa in (.7, .8, .9, .95, 1.01):
                name = name_of(weight, kappa)
                SELECTIVE.clear()
                SELECTIVE.add(name)
                w = add_selective(w0, validation, weight, kappa)
                costs = json.loads(json.dumps(costs0))
                costs["restoration"][f"{name}@{g3.LOOK}"] = costs0["restoration"][f"task2@{g3.LOOK}"]
                costs["restoration"][f"{name}@{g3.SECOND}"] = 0.
                g3.RESTORATIONS = (*v.BASE[:-1], name)  # replaces plain task2
                try:
                    row = v.judge(w, model, costs, v.BASE_POLICY, rng)
                finally:
                    g3.RESTORATIONS = v.BASE
                row["unsure_share_lowlight"] = float(w[f"{name}@{g3.LOOK}|extra"][w.axis == "lowlight"].mean())
                report[name] = row
                print(name, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()
                             if k in ("gain_over_cascade_at_mix", "restoration_harm_reduction", "min_loco", "failed",
                                      "p_harm_reduction", "p_all_folds", "p_both", "unsure_share_lowlight")},
                      {k: tuple(x) for k, x in row["table"].items()}, flush=True)
    finally:
        g3.outcomes = ORIGINAL_OUTCOMES
    with open(out, "w", newline="\n") as handle:
        handle.write(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
