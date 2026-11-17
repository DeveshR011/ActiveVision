"""Report-only, development pool: robust policy tables. Each predicted axis gets the restoration (and, for 'perkey',
the second-look mode and tau) with the best MEDIAN over training categories of the mean utility on that category's
states predicted there, instead of the pooled mean. The gate never sees the category; only fitting groups by it.
Recogniser trained once on training-pool states; statistics v2; everything else as pilot_full6. Not evidence."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import pilot_full as pf  # noqa: E402
import pilot_full3 as p3  # noqa: E402
import pilot_full6 as p6  # noqa: E402

from activevision.experiments import cad3_g2 as g2  # noqa: E402


def median_over_categories(part, rf, rs, tau, P):
    u = pf.outcome(part, rf, rs, tau, P).utility.to_numpy()
    return float(pd.Series(u).groupby(part.category.to_numpy()).mean().median())


class Robust:
    def __init__(self, model, cols, feature_cost, menu, kind):
        self.model, self.cols, self.fc, self.menu, self.kind = model, tuple(cols), feature_cost, menu, kind

    def fit(self, tr, P):
        predicted = self.model.predict(tr[list(self.cols)].to_numpy(float))
        self.table = {}
        for key in sorted(set(predicted)):
            part = tr[predicted == key]
            if self.kind == "global":
                stop = part["correct128|none"].to_numpy(int)
                scores = {r: float(pd.Series(part[f"correct128|{r}"].to_numpy(int) - stop - pf.W * P[0][r])
                                   .groupby(part.category.to_numpy()).mean().median()) for r in self.menu}
                self.table[key] = max(scores, key=lambda r: (scores[r], r == "none"))
            else:
                best = None
                for rf in self.menu:
                    for mode in ("none", "same"):
                        for t in pf.TAUS:
                            v = median_over_categories(part, rf, rf if mode == "same" else "none", t, P)
                            if best is None or v > best[0] + 1e-12:
                                best = (v, rf, mode, t)
                self.table[key] = best[1:]
        if self.kind == "global":
            rf = np.array([self.table[k] for k in predicted], dtype=object)
            best = None
            for mode in ("none", "same"):
                for t in pf.TAUS:
                    u = pf.outcome(tr, rf, rf if mode == "same" else "none", t, P).utility.to_numpy()
                    v = float(pd.Series(u).groupby(tr.category.to_numpy()).mean().median())
                    if best is None or v > best[0] + 1e-12:
                        best = (v, mode, t)
            self.mode, self.tau = best[1], best[2]
        return self

    def apply(self, va, P):
        predicted = self.model.predict(va[list(self.cols)].to_numpy(float))
        if self.kind == "global":
            rf = np.array([self.table.get(k, "none") for k in predicted], dtype=object)
            out = pf.outcome(va, rf, rf if self.mode == "same" else "none", self.tau, P)
        else:
            parts = []
            for key in sorted(set(predicted)):
                m = predicted == key
                rf, mode, t = self.table.get(key, ("none", "none", 1.0))
                part = pf.outcome(va[m], rf, rf if mode == "same" else "none", t, P)
                part.index = va.index[m]
                parts.append(part)
            out = pd.concat(parts).loc[va.index].reset_index(drop=True)
        out["cost"] = out["cost"] + self.fc
        out["utility"] = out["utility"] - pf.W * self.fc
        return out


def main(menu_name, out_path, feature_cost, designs):
    menu = p3.MENUS[menu_name]
    pf.MENU, pf.RESTORE = menu, menu[1:]
    P, _ = p3.prices(menu)
    w = pf.load(extra=("ref", "learned", "task", "task2")).merge(pd.read_csv(pf.OUT / "dev_features_v2.csv"),
                                                         on=["source_sha256", "axis", "severity"], validate="one_to_one")
    folds = list(GroupKFold(5).split(w, groups=w.source_sha256))
    cas, fix = [], []
    for tr, va in folds:
        cas.append(pf.Cascade(False).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
        fix.append(pf.Cascade(True).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
    cascade, fixed = pd.concat(cas).loc[w.index], pd.concat(fix).loc[w.index]
    report = {}
    for spec in designs:
        kind, fset = spec.split("|")
        cols = p6.SETS[fset]
        model = p6.recogniser(cols, "axis")
        make = lambda: Robust(model, cols, feature_cost, menu, kind)  # noqa: E731
        applied = pd.concat([make().fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va])
                             for tr, va in folds]).loc[w.index]
        m = pf.metrics(w, applied, cascade, fixed, P)
        loco, tables = {}, {}
        for c in sorted(set(w.category)):
            inside = (w.category == c).to_numpy()
            d = make().fit(w[~inside], P)
            loco[c] = float(d.apply(w[inside], P).utility.mean())
            tables[c] = d.table if kind != "global" else {**d.table, "_tau": d.tau, "_mode": d.mode}
        deploy = g2.deployment_feasibility(applied, target_risk=p3.REVIEW_TARGET)
        rl = pf.rules(m, loco, deploy)
        rec = {"feature_price_units": feature_cost, **pf.r4(m), "loco": pf.r4(loco), "loco_tables": tables,
               "deployment": [pf.r4({k: v for k, v in h.items() if k in ("evaluation_coverage", "evaluation_selective_risk")})
                              for h in deploy["halves"]],
               "by_category_over_cascade": pf.r4({c: applied.utility[g.index].mean() - cascade.utility[g.index].mean()
                                                  for c, g in w.groupby("category")}),
               "restorations_used": applied.restoration.value_counts().to_dict(),
               "rules": rl, "qualifies": all(rl.values()), "failed": [k for k, v in rl.items() if not v]}
        report[spec] = rec
        print(f"\n{menu_name} {spec} (features {feature_cost} units): failed {rec['failed']}", flush=True)
        print(json.dumps({k: rec[k] for k in ("gain_over_stop", "gain_over_cascade_at_mix", "harm_at_half_anomalous",
                                              "restoration_rate", "restoration_harm_reduction", "min_restored_per_category",
                                              "headroom", "loco", "by_category_over_cascade", "deployment",
                                              "restorations_used")}), flush=True)
        print("Middle_Frame held-out table", tables["Aluminum_Middle_Frame"], "\nPc held-out table", tables["Aluminum_Pc"], flush=True)
    with open(out_path, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:])
