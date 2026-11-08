"""Report-only, development pool: a recogniser gate whose table maps each predicted axis (or condition) to its own
(first-look restoration, second-look mode, re-inspection tau), fitted on the training states predicted there.
Rules, prices, feature cost and the stricter review target as in pilot_full3. Not evidence."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import pilot_full as pf  # noqa: E402
import pilot_full2 as p2  # noqa: E402
import pilot_full3 as p3  # noqa: E402

from activevision.experiments import cad3_g2 as g2  # noqa: E402

MIN_STATES = 40  # a predicted key with fewer training states gets the global choice


def best_choice(part, P, menu):
    best = None
    for rf in menu:
        for mode in ("none", "same"):
            rs = rf if mode == "same" else "none"
            for t in pf.TAUS:
                v = pf.outcome(part, rf, rs, t, P).utility.mean()
                if best is None or v > best[0] + 1e-12:
                    best = (v, rf, mode, t)
    return best[1:]


class TableDesign:
    def __init__(self, features, target, menu, feature_cost):
        self.features, self.target, self.menu, self.feature_cost = tuple(features), target, menu, feature_cost

    def keys(self, w):
        return (w.axis.astype(str) + "|" + w.severity.astype(str)).to_numpy() if self.target == "condition" \
            else w.axis.to_numpy()

    def fit(self, tr, P):
        x = tr[list(self.features)].to_numpy(float)
        self.model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x, self.keys(tr))
        predicted = self.model.predict(x)
        self.default = best_choice(tr, P, self.menu)
        self.table = {}
        for key in sorted(set(predicted)):
            m = predicted == key
            self.table[key] = best_choice(tr[m], P, self.menu) if m.sum() >= MIN_STATES else self.default
        return self

    def apply(self, va, P):
        predicted = self.model.predict(va[list(self.features)].to_numpy(float))
        parts = []
        for key in sorted(set(predicted)):
            m = predicted == key
            rf, mode, t = self.table.get(key, self.default)
            part = pf.outcome(va[m], rf, rf if mode == "same" else "none", t, P)
            part.index = va.index[m]
            parts.append(part)
        out = pd.concat(parts).loc[va.index]
        out["cost"] = out["cost"] + self.feature_cost
        out["utility"] = out["utility"] - pf.W * self.feature_cost
        return out.reset_index(drop=True)


def main(menu_name, out_path, designs):
    menu = p3.MENUS[menu_name]
    pf.MENU, pf.RESTORE = menu, menu[1:]
    P, feature_cost = p3.prices(menu)
    w = p2.with_relative(pf.load(extra=("ref", "learned", "task")), pd.read_csv(pf.OUT / "reference_features.csv"))
    folds = list(GroupKFold(5).split(w, groups=w.source_sha256))
    cas, fix = [], []
    for tr, va in folds:
        cas.append(pf.Cascade(False).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
        fix.append(pf.Cascade(True).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
    cascade, fixed = pd.concat(cas).loc[w.index], pd.concat(fix).loc[w.index]
    sets = {"raw": p2.RAW, "rel": p2.REL, "rel+raw": p2.REL + p2.RAW}
    report = {}
    for spec in designs:
        fset, target = spec.split("|")
        make = lambda: TableDesign(sets[fset], target, menu, feature_cost)  # noqa: E731
        parts = []
        for tr, va in folds:
            d = make().fit(w.iloc[tr], P)
            parts.append(d.apply(w.iloc[va], P).set_index(w.index[va]))
        applied = pd.concat(parts).loc[w.index]
        m = pf.metrics(w, applied, cascade, fixed, P)
        loco, tables = {}, {}
        for c in sorted(set(w.category)):
            inside = (w.category == c).to_numpy()
            d = make().fit(w[~inside], P)
            loco[c] = float(d.apply(w[inside], P).utility.mean())
            tables[c] = {k: [v[0].replace("classical:", ""), v[1], v[2]] for k, v in d.table.items()}
        deploy = g2.deployment_feasibility(applied, target_risk=p3.REVIEW_TARGET)
        rl = pf.rules(m, loco, deploy)
        rec = {**pf.r4(m), "loco": pf.r4(loco), "loco_tables": tables,
               "deployment": [pf.r4({k: v for k, v in h.items() if k in ("evaluation_coverage", "evaluation_selective_risk")})
                              for h in deploy["halves"]],
               "by_category_over_cascade": pf.r4({c: applied.utility[g.index].mean() - cascade.utility[g.index].mean()
                                                  for c, g in w.groupby("category")}),
               "restorations_used": applied.restoration.value_counts().to_dict(),
               "rules": rl, "qualifies": all(rl.values()), "failed": [k for k, v in rl.items() if not v]}
        report[spec] = rec
        print(f"\n{menu_name} {spec}: failed {rec['failed']}", flush=True)
        print(json.dumps({k: rec[k] for k in ("gain_over_stop", "gain_over_cascade_at_mix", "gain_over_best_fixed",
                                              "harm_at_half_anomalous", "restoration_rate", "restoration_harm_reduction",
                                              "min_restored_per_category", "headroom", "loco",
                                              "by_category_over_cascade", "deployment", "restorations_used")}), flush=True)
        print("Middle_Frame held-out table:", json.dumps(tables["Aluminum_Middle_Frame"]), flush=True)
    with open(out_path, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
