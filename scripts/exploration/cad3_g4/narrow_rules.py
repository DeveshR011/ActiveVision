"""Exploration for g4, report-only: g3's development rules on the narrowed population (clean; lowlight and blur at
severities 3-5). g3's recalibration (fitted on the narrowed validation ledger), trimmed-mean table policy, cascade,
metrics and margins, unchanged; the recogniser is g3's model class trained on the narrowed training-pool table.
Prices are g3's frozen costs unless a gate price is given. Development and validation pools only.

Also: a source bootstrap of the seven category folds (fold policies fitted once, outcomes resampled by source).

Usage: py -3.14 -I scripts/exploration/cad3_g4/narrow_rules.py <ledger_dir> <recogniser_table> <out.json> [gate_price]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate

CONDITIONS = (("clean", 0), ("lowlight", 3), ("lowlight", 4), ("lowlight", 5), ("blur", 3), ("blur", 4), ("blur", 5))


def main(ledgers, table, out, gate_price=None):
    g3.CONDITIONS = CONDITIONS
    ledgers = Path(ledgers)
    validation = pd.read_csv(ledgers / "validation_ledger.csv")
    development = pd.read_csv(ledgers / "development_ledger.csv")
    maps = g3.recalibration_maps(validation, 1 / 3)
    w = g3.recalibrated(development, maps)
    model = gate.train_recogniser(pd.read_csv(table))
    g3.check_recogniser(model, w)
    costs = g3.prices()
    if gate_price is not None:
        costs["gate"] = float(gate_price)
    predicted = model.predict(gate.matrix(w))
    record = g3.development_record(w, model, costs, 1 / 3)
    final = g3.TablePolicy.fit(w, model, costs)
    folds = {c: g3.TablePolicy.fit(w[w.category != c], model, costs).apply(w[w.category == c], costs)
             for c in g3.CATEGORIES}
    by_axis = {c: {a: round(float(g.utility.mean()), 4) for a, g in f.groupby(w[w.category == c].axis.to_numpy())}
               for c, f in folds.items()}
    rng = np.random.default_rng(20261109)
    per_source = {c: f.groupby("source_sha256").utility.mean().to_numpy() for c, f in folds.items()}
    draws = np.array([[v[rng.integers(0, len(v), len(v))].mean() for v in per_source.values()] for _ in range(2000)])
    report = {"costs": costs, "axis_accuracy": float((predicted == w.axis.to_numpy()).mean()),
              "record": record, "table": final.table, "fold_by_axis": by_axis,
              "bootstrap": {"p_all_folds_ge_0.01": float((draws.min(axis=1) >= .01).mean()),
                            "p_all_folds_ge_0.015": float((draws.min(axis=1) >= .015).mean())}}
    keep = ("gain_over_stop", "gain_over_cascade_at_mix", "harm_at_half_anomalous", "restoration_rate",
            "restoration_harm_reduction", "min_restorations_per_category", "sequential_oracle_gain",
            "report_only_gain_over_best_fixed", "failed")
    print(json.dumps({k: record[k] for k in keep}, indent=1, default=str))
    print("loco", {k[:12]: round(v, 4) for k, v in record["loco_gain_over_stop"].items()})
    print("deployment", [(round(h.get("evaluation_coverage", 0), 4), round(h.get("evaluation_selective_risk") or 0, 4))
                         for h in record["deployment_feasibility"]["halves"]])
    print("axis accuracy", round(report["axis_accuracy"], 4), "| table", final.table)
    print("fold by axis", json.dumps(by_axis))
    print("bootstrap", report["bootstrap"])
    with open(out, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1, default=str)


if __name__ == "__main__":
    main(*sys.argv[1:4], *(sys.argv[4:5] or [None]))
