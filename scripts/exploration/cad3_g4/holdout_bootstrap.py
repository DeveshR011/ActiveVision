"""Exploration for g4, report-only: the category-fold risk at the hold-out's size. The seven fold policies of the
fault-balanced design (each fitted on the other six categories' development states, as narrow_rules.py fits them) are
applied to their own category; per-source utilities are then resampled 100 normal + 50 anomalous per category (the
hold-out's 150 per category), 4,000 draws, as g3's spec did. Development, validation and training pools only.

Usage: py -3.14 -I scripts/exploration/cad3_g4/holdout_bootstrap.py <balanced_dir> <recogniser_table> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate

DRAWS, SEED, NORMAL, ANOMALOUS = 4000, 20261109, 100, 50


def main(balanced, table, out):
    balanced = Path(balanced)
    g3.CONDITIONS = (("clean", 0), ("lowlight", "s"), ("blur", "s"))  # three states per source, as balanced.py
    maps = g3.recalibration_maps(pd.read_csv(balanced / "validation_ledger.csv"), 1 / 3)
    w = g3.recalibrated(pd.read_csv(balanced / "development_ledger.csv"), maps)
    model = gate.train_recogniser(pd.read_csv(table))
    costs = g3.prices()
    rng = np.random.default_rng(SEED)
    draws, report = [], {"draws": DRAWS, "seed": SEED, "per_category_sample": f"{NORMAL} normal + {ANOMALOUS} anomalous",
                         "gate_price": costs["gate"], "categories": {}}
    for c in g3.CATEGORIES:
        part = w[w.category == c]
        applied = g3.TablePolicy.fit(w[w.category != c], model, costs).apply(part, costs)
        per_source = applied.assign(label=part.label.to_numpy()).groupby("source_sha256").agg(
            utility=("utility", "mean"), label=("label", "first"))
        normal = per_source.utility[per_source.label == 0].to_numpy()
        anomalous = per_source.utility[per_source.label == 1].to_numpy()
        sample = (normal[rng.integers(0, len(normal), (DRAWS, NORMAL))].sum(axis=1)
                  + anomalous[rng.integers(0, len(anomalous), (DRAWS, ANOMALOUS))].sum(axis=1)) / (NORMAL + ANOMALOUS)
        draws.append(sample)
        report["categories"][c] = {"fold_at_mix": float((2 * normal.mean() + anomalous.mean()) / 3),
                                   "spread_sd": float(sample.std(ddof=1)),
                                   "interval_95": [float(np.quantile(sample, .025)), float(np.quantile(sample, .975))]}
    minimum = np.min(draws, axis=0)
    report.update({"p_all_seven_ge_0.01": float((minimum >= .01).mean()),
                   "p_all_seven_ge_0.015": float((minimum >= .015).mean()),
                   # stress: g3's folds fell by 0.009 on average (at most 0.033) from development to calibration
                   "p_all_seven_ge_0.01_if_every_fold_falls_by": {
                       str(d): float((minimum - d >= .01).mean()) for d in (.01, .02, .03)}})
    with open(out, "w", newline="\n") as handle:
        handle.write(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
