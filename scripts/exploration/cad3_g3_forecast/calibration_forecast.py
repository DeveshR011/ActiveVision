"""Report-only forecast of g3's hold-out checks on the calibration pool, which ``calibrate`` had already scored for the
review threshold. Uses the sealed policy, fold policies and cascade as they are; refits nothing; reads no hold-out
data. Kept outside scripts/exploration/cad3_g3/ because the g3 seal hashes every script there.

Run from the repository root: py -3.14 -I scripts/exploration/cad3_g3_forecast/calibration_forecast.py <out.json>
"""
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

import __main__
from activevision.experiments import cad3_g3 as g3

__main__.TablePolicy, __main__.Fixed = g3.TablePolicy, g3.Fixed  # the bundle was pickled by the CLI (runner as __main__)
DRAWS, SEED, HOLDOUT_PER_CATEGORY = 2000, 20261108, 150


def phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def main(out):
    policy, bundle, maps = g3.load_policy()
    costs = policy["costs"]
    w = g3.recalibrated(pd.read_csv("outputs/cad3_g3/calibration_ledger.csv"), maps)
    applied, cascade = bundle["policy"].apply(w, costs), bundle["cascade"].apply(w, costs)
    rng = np.random.default_rng(SEED)
    record = {"pool": "calibration (840 sources, 9,240 states)", "report_only": True, "categories": {}}
    product = 1.
    for c in g3.CATEGORIES:
        per_source = bundle["folds"][c].apply(w[w.category == c], costs).groupby("source_sha256").utility.mean()
        v = per_source.to_numpy()
        boot = v[rng.integers(0, len(v), (DRAWS, len(v)))].mean(axis=1)
        se_c, se_h = v.std(ddof=1) / sqrt(len(v)), v.std(ddof=1) / sqrt(HOLDOUT_PER_CATEGORY)
        p_holdout = phi((v.mean() - .01) / sqrt(se_c ** 2 + se_h ** 2))
        product *= p_holdout
        record["categories"][c] = {"fold_gain": float(v.mean()), "interval_95": [float(np.quantile(boot, .025)),
                                                                                 float(np.quantile(boot, .975))],
                                   "p_calibration_resample_ge_.01": float((boot >= .01).mean()),
                                   "p_holdout_fold_ge_.01_normal_approx": float(p_holdout)}
    gap = (applied.utility.to_numpy() - cascade.utility.to_numpy())
    per_source_gap = pd.Series(gap).groupby(applied.source_sha256.to_numpy()).mean().to_numpy()
    se = per_source_gap.std(ddof=1)
    p_cascade = phi((per_source_gap.mean() - .005) / sqrt(se ** 2 / len(per_source_gap) + se ** 2 / 1050))
    record.update({"gain_over_stop": float(applied.utility.mean()),
                   "gain_over_cascade": float(applied.utility.mean() - cascade.utility.mean()),
                   "harmful_action_rate": float(applied.harm.mean()),
                   "p_holdout_gain_over_cascade_ge_.005_normal_approx": float(p_cascade),
                   "p_holdout_all_seven_folds_normal_approx_independent": float(product),
                   "method": "normal approximation: calibration mean as the estimate, variance of the calibration "
                             "mean plus the hold-out sampling variance (150 sources per category, 1,050 overall); "
                             "categories treated as independent"})
    Path(out).write_text(json.dumps(record, indent=1) + "\n", newline="\n") if False else \
        open(out, "w", newline="\n").write(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
