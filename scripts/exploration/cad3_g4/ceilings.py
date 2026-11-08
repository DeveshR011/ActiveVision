"""Exploration for g4, report-only, development pool only: how much the action menu allows per category.

For each category: the in-sample best table keyed by the true axis, by the true condition (axis, severity), the
per-state hindsight oracle, and the category fold of trimmed-mean tables keyed by the true axis and by the true
condition (an upper bound on what a perfect recogniser of each would give).

Usage: py -3.14 -I scripts/exploration/cad3_g4/ceilings.py <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g3 as g3


class Keyed(g3.TablePolicy):
    """Table keyed on a column of the ledger; ``trim`` chooses the trimmed mean over categories or the plain mean."""

    column, trim = "axis", True

    def keys(self, w):
        return w[self.column].astype(str).to_numpy() if self.column == "axis" else \
            (w.axis.astype(str) + ":" + w.severity.astype(str)).to_numpy()

    @classmethod
    def fit_keyed(cls, w, costs_now, column, trim):
        policy = cls(None, {}, costs_now["gate"])
        policy.column, policy.trim = column, trim
        keys = policy.keys(w)
        for key in sorted(set(keys)):
            part = w[keys == key]
            groups = part.category.to_numpy()
            best = None
            for r, mode, tau in g3.candidates():
                u = g3.outcomes(part, r, mode, tau, costs_now).utility.to_numpy()
                value = g3.trimmed_mean(pd.Series(u).groupby(groups).mean().to_numpy()) if trim else float(u.mean())
                if best is None or value > best[0] + 1e-12:
                    best = (value, (r, mode, tau))
            policy.table[key] = best[1]
        return policy


def main(out):
    maps = json.loads(open("outputs/cad3_g3_policy/recalibration.json").read())["maps"]
    dev = g3.recalibrated(pd.read_csv("outputs/cad3_g3/development_ledger.csv"), maps)
    costs = g3.prices()
    report = {}
    for c in g3.CATEGORIES:
        inside, others = dev[dev.category == c], dev[dev.category != c]
        row = {"oracle": float(g3.oracle_utility(inside, costs).mean() - costs["gate"] * g3.COST_WEIGHT)}
        for column in ("axis", "condition"):
            row[f"own_{column}"] = float(Keyed.fit_keyed(inside, costs, column, False).apply(inside, costs).utility.mean())
            row[f"fold_{column}"] = float(Keyed.fit_keyed(others, costs, column, True).apply(inside, costs).utility.mean())
        report[c] = row
        print(c[:14], {k: round(v, 4) for k, v in row.items()}, flush=True)
    with open(out, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
