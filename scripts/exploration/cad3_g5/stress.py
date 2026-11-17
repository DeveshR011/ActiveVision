"""Exploration for g5, report-only: g4 against the selective-fusion candidate under development-to-hold-out shrinkage.
Validation and development pools only; never calibration or the hold-out.

For each design, the joint hold-out-size bootstrap of variants.py (harm reduction from the out-of-fold policy, the
seven folds from the fold policies; 100 normal + 50 anomalous per category, 4,000 draws), with every fold lowered by
d and harm reduction lowered by h. The stress sizes are g4's own development-to-calibration falls (weakest fold 0.013,
harm reduction 0.067), and twice those.

Usage: py -3.14 -I scripts/exploration/cad3_g5/stress.py <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import selective as sel  # noqa: E402
import variants as v  # noqa: E402

from activevision.experiments import cad3_g3 as g3  # noqa: E402
from activevision.experiments import cad3_g4 as g4  # noqa: E402

FALLS = ((0., 0.), (.013, .067), (.026, .134))


def per_source(w, model, costs):
    oof = g3.out_of_fold(w, model, costs)["policy"]
    fold = pd.concat([g3.TablePolicy.fit(w[w.category != c], model, costs).apply(w[w.category == c], costs)
                      for c in g4.CATEGORIES]).set_index("state_id").loc[w.state_id.to_numpy()].utility.to_numpy()
    stop, first = oof.stop_correct.to_numpy(int), oof.first_correct.to_numpy(int)
    restored = oof.restoration.to_numpy() != "none"
    cand = sum(((stop == 1) & (w[f"{r}@{g3.LOOK}|correct"].to_numpy(int) == 0)).astype(int) for r in g3.RESTORATIONS[1:])
    return pd.DataFrame({"source": w.source_sha256, "category": w.category, "label": w.label, "states": 1,
                         "restored": restored.astype(int), "harmed": (restored & (stop == 1) & (first == 0)).astype(int),
                         "cand": cand, "fold": fold}).groupby(["source", "category", "label"], as_index=False).sum()


def stressed(s, k, rng):
    groups = {(c, y): part.index.to_numpy() for (c, y), part in s.groupby(["category", "label"])}
    hr, low = [], []
    for _ in range(v.DRAWS):
        d = s.loc[np.concatenate([rng.choice(ix, 100 if y == 0 else 50) for (c, y), ix in groups.items()])]
        hr.append(1 - (d.harmed.sum() / d.restored.sum()) / (d.cand.sum() / (k * d.states.sum())))
        low.append((d.groupby("category").fold.sum() / d.groupby("category").states.sum()).min())
    hr, low = np.array(hr), np.array(low)
    return {f"fold_fall_{d}_hr_fall_{h}": float(((low - d >= .01) & (hr - h >= .25)).mean()) for d, h in FALLS}


def main(out):
    maps = json.loads((g4.POLICY / "recalibration.json").read_text())["maps"]
    validation = g3.recalibrated(pd.read_csv(g4.OUTPUT / "validation_ledger.csv"), maps)
    w0 = g3.recalibrated(pd.read_csv(g4.OUTPUT / "development_ledger.csv"), maps)
    model, costs0 = g4.recogniser(), g4.prices()
    report = {"falls": [list(f) for f in FALLS]}
    report["g4"] = stressed(per_source(w0, model, costs0), len(v.BASE) - 1, np.random.default_rng(v.SEED))
    name = sel.name_of(.7, .7)
    sel.SELECTIVE.add(name)
    w = sel.add_selective(w0, validation, .7, .7)
    costs = json.loads(json.dumps(costs0))
    costs["restoration"][f"{name}@{g3.LOOK}"] = costs0["restoration"][f"task2@{g3.LOOK}"]
    costs["restoration"][f"{name}@{g3.SECOND}"] = 0.
    g3.outcomes, g3.RESTORATIONS = sel.outcomes, (*v.BASE[:-1], name)
    try:
        report[name] = stressed(per_source(w, model, costs), len(g3.RESTORATIONS) - 1, np.random.default_rng(v.SEED))
    finally:
        g3.outcomes, g3.RESTORATIONS = sel.ORIGINAL_OUTCOMES, v.BASE
    with open(out, "w", newline="\n") as handle:
        handle.write(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
