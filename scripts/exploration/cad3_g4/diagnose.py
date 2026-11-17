"""Exploration for g4, report-only, development and validation pools only (never calibration or the hold-out).

For each category c, with g3's frozen prices, recalibration and recogniser:
- g3: the trimmed-mean table fitted on the other six categories' development states (g3's category fold);
- cascade: no restoration, tau fitted on the other six;
- val: a table fitted on c's own validation pool only (same candidates, pooled mean over c's validation states),
  so nothing of c's development is used;
- own: a table fitted in-sample on c's development (an optimistic ceiling, not a policy);
each scored on c's development states, overall and by true axis.

Usage: py -3.14 -I scripts/exploration/cad3_g4/diagnose.py <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g3 as g3


class PooledTable(g3.TablePolicy):
    """g3's table, choosing each entry by the plain mean (one category: the trimmed mean would drop it all)."""

    @classmethod
    def fit(cls, w, model, costs_now):
        keys = model.predict(g3.gate.matrix(w))
        table = {}
        for key in sorted(set(keys)):
            part = w[keys == key]
            best = None
            for r, mode, tau in g3.candidates():
                value = float(g3.outcomes(part, r, mode, tau, costs_now).utility.mean())
                if best is None or value > best[0] + 1e-12:
                    best = (value, (r, mode, tau))
            table[str(key)] = best[1]
        return cls(model, table, costs_now["gate"])


def load():
    maps = json.loads(open("outputs/cad3_g3_policy/recalibration.json").read())["maps"]
    dev = g3.recalibrated(pd.read_csv("outputs/cad3_g3/development_ledger.csv"), maps)
    val = g3.recalibrated(pd.read_csv("outputs/cad3_g3/validation_ledger.csv"), maps)
    return dev, val, g3.prices(), g3.recogniser()


def main(out):
    dev, val, costs, model = load()
    report = {}
    for c in g3.CATEGORIES:
        inside, others = dev[dev.category == c], dev[dev.category != c]
        policies = {"g3": g3.TablePolicy.fit(others, model, costs),
                    "val": PooledTable.fit(val[val.category == c], model, costs),
                    "own": PooledTable.fit(inside, model, costs)}
        cascade = g3.Fixed.fit(others, costs).apply(inside, costs)
        row = {"cascade": float(cascade.utility.mean())}
        for name, policy in policies.items():
            applied = policy.apply(inside, costs)
            row[name] = float(applied.utility.mean())
            row[f"{name}_by_axis"] = {a: round(float(g.utility.mean()), 4)
                                      for a, g in applied.groupby(inside.axis.to_numpy())}
            row[f"{name}_table"] = policy.table
        row["cascade_by_axis"] = {a: round(float(g.utility.mean()), 4) for a, g in cascade.groupby(inside.axis.to_numpy())}
        report[c] = row
        print(c[:14], {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)
    with open(out, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
