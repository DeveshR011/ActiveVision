"""Exploration for g5, report-only: a fused first look. The restored 128 px look votes together with the unrestored one
(STOP's own look) instead of replacing it: z = w * logit(q_restored) + (1 - w) * logit(q_unrestored), with q the
recalibrated probabilities, then one more logit shift per category fitted on validation exactly as g3 recalibrates a
look. Validation and development pools only (g4's frozen-runner ledgers); never calibration or the hold-out.

Reports, per axis on development, states where the look harms (STOP right, look wrong) and helps (STOP wrong, look
right), for the plain restored look and for fused looks at several weights.

Usage: py -3.14 -I scripts/exploration/cad3_g5/fusion_probe.py <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g4 as g4

WEIGHTS = (.3, .4, .5, .6, .7)


def fused_prob(w, restoration, weight, size=g3.LOOK):
    z = weight * g3.logit(w[f"{restoration}@{size}|prob"]) + (1 - weight) * g3.logit(w[f"none@{size}|prob"])
    return 1 / (1 + np.exp(-z))


def fuse_shifts(validation, restoration, weight, mix):
    p = fused_prob(validation, restoration, weight)
    return {c: g3.fit_shift(p[validation.category == c], validation.label[validation.category == c], mix)
            for c in g4.CATEGORIES}


def fused_correct(w, restoration, weight, shifts):
    z = g3.logit(fused_prob(w, restoration, weight)) - w.category.map(shifts).to_numpy(float)
    return ((z >= 0).astype(int) == w.label.to_numpy(int)).astype(int)


def main(out):
    maps = json.loads((g4.POLICY / "recalibration.json").read_text())["maps"]
    validation = g3.recalibrated(pd.read_csv(g4.OUTPUT / "validation_ledger.csv"), maps)
    w = g3.recalibrated(pd.read_csv(g4.OUTPUT / "development_ledger.csv"), maps)
    stop = w[f"none@{g3.LOOK}|correct"].to_numpy(int)
    record = {}
    for restoration in ("task2", "classical:unsharp"):
        rows = {"plain": w[f"{restoration}@{g3.LOOK}|correct"].to_numpy(int)}
        for weight in WEIGHTS:
            rows[f"fused_{weight}"] = fused_correct(w, restoration, weight, fuse_shifts(validation, restoration, weight, 1 / 3))
        for name, correct in rows.items():
            for axis in g4.AXES:
                m = (w.axis == axis).to_numpy()
                record[f"{restoration}|{name}|{axis}"] = {
                    "harmed": int(((stop == 1) & (correct == 0))[m].sum()),
                    "helped": int(((stop == 0) & (correct == 1))[m].sum()), "states": int(m.sum())}
    with open(out, "w", newline="\n") as handle:
        handle.write(json.dumps(record, indent=1) + "\n")
    table = pd.DataFrame(record).T
    table["net"] = table.helped - table.harmed
    print(table.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
