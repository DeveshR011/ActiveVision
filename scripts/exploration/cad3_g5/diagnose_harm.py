"""Exploration for g5, report-only: where g4's selected restorations harm. Development and validation pools only, from
g4's frozen-runner ledgers; never calibration or the hold-out.

g4's out-of-fold policy outcomes (as its development rules computed them) are broken down by axis, severity and
category: restored states, states the restoration harmed (STOP right, restored first look wrong) and helped. Then a
diagnostic of gating restoration on the unrestored first look's confidence (which STOP already pays for): how many
harmed and helped restorations stay when only states below a confidence rho are restored.

Usage: py -3.14 -I scripts/exploration/cad3_g5/diagnose_harm.py <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g4 as g4


def load():
    maps = json.loads((g4.POLICY / "recalibration.json").read_text())["maps"]
    w = g3.recalibrated(pd.read_csv(g4.OUTPUT / "development_ledger.csv"), maps)
    return w, g4.recogniser(), g4.prices()


def main(out):
    w, model, costs = load()
    oof = g3.out_of_fold(w, model, costs)["policy"]
    stop, first = oof.stop_correct.to_numpy(int), oof.first_correct.to_numpy(int)
    restored = oof.restoration.to_numpy() != "none"
    frame = pd.DataFrame({"axis": w.axis, "severity": w.severity, "category": w.category, "label": w.label,
                          "restoration": oof.restoration, "restored": restored.astype(int),
                          "harmed": (restored & (stop == 1) & (first == 0)).astype(int),
                          "helped": (restored & (stop == 0) & (first == 1)).astype(int),
                          "stop_conf": w[f"none@{g3.LOOK}|conf"].to_numpy()})
    candidate = np.concatenate([(stop == 1) & (w[f"{r}@{g3.LOOK}|correct"].to_numpy(int) == 0)
                                for r in g3.RESTORATIONS[1:]])
    baseline = float(candidate.mean())
    table = frame.groupby(["axis", "severity", "category"])[["restored", "harmed", "helped"]].sum()
    by_axis = frame.groupby(["axis", "severity"])[["restored", "harmed", "helped"]].sum()
    gating = {}
    for rho in (.55, .6, .7, .8, .9, .95, .99, 1.01):
        keep = restored & (frame.stop_conf.to_numpy() < rho)
        harmed = int(frame.harmed.to_numpy()[keep].sum())
        gating[str(rho)] = {"restored": int(keep.sum()), "harmed": harmed,
                            "helped": int(frame.helped.to_numpy()[keep].sum()),
                            "harm_reduction": float(1 - harmed / keep.sum() / baseline) if keep.any() else None}
    record = {"baseline_harmful_rate": baseline, "states": int(len(w)),
              "by_axis_severity": {f"{a}:{v}": r for (a, v), r in by_axis.to_dict(orient="index").items()},
              "by_axis_severity_category": {f"{a}:{v}:{c}": r for (a, v, c), r in table.to_dict(orient="index").items()
                                            if r["restored"]},
              "stop_confidence_gating": gating}
    with open(out, "w", newline="\n") as handle:
        handle.write(json.dumps(record, indent=1) + "\n")
    print("baseline", round(baseline, 4))
    print(by_axis.assign(rate=lambda d: (d.harmed / d.restored.clip(lower=1)).round(3)))
    print(frame[frame.restored == 1].groupby(["axis", "category"])[["restored", "harmed", "helped"]].sum())
    for k, v in gating.items():
        print("rho", k, v)


if __name__ == "__main__":
    main(sys.argv[1])
