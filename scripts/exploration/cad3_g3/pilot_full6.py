"""Report-only, development pool: pilot_full5 (recogniser trained once on training-pool states; development fits only
the policy table) with a choice of gate statistics: v1 (g1's five), v2 (features_v2's eight) or both. The chosen
statistics are priced (measured here) and charged on every state. Not evidence."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import features_v2 as f2  # noqa: E402
import pilot_full as pf  # noqa: E402
import pilot_full2 as p2  # noqa: E402
import pilot_full3 as p3  # noqa: E402
import pilot_full4 as p4  # noqa: E402

from activevision.experiments import cad3_g2 as g2  # noqa: E402
from activevision.experiments import restoration_r1 as r1  # noqa: E402

SETS = {"v1": p2.RAW, "v2": f2.V2, "v1+v2": tuple(p2.RAW) + tuple(f2.V2)}
TRAIN = pd.read_csv(pf.OUT / "recogniser_train_features_v2.csv")


def feature_price(name):
    unit = float(json.loads(Path("outputs/cad3_g2/costs.json").read_text())["unit_seconds"])
    view = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    fns = {"v1": [r1.view_features], "v2": [f2.features], "v1+v2": [r1.view_features, f2.features]}[name]
    def call():
        for fn in fns:
            fn(view)
    for _ in range(20):
        call()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(100):
            call()
        times.append((time.perf_counter() - start) / 100)
    return float(np.median(times)) / unit


def recogniser(cols, target):
    y = (TRAIN.axis + "|" + TRAIN.severity.astype(str)).to_numpy() if target == "condition" else TRAIN.axis.to_numpy()
    return HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(TRAIN[list(cols)].to_numpy(float), y)


class Global(p3.Design):
    def __init__(self, model, cols, feature_cost, min_gain=0.):
        super().__init__("recognise", min_gain, cols, "axis", feature_cost)
        self.fixed = model

    def fit(self, tr, P):
        g = self.gate
        g.model = self.fixed
        predicted = g.model.predict(tr[list(g.features)].to_numpy(float))
        stop = tr["correct128|none"].to_numpy(int)
        g.table = {}
        for key in sorted(set(predicted)):
            m = predicted == key
            gains = {r: float((tr[f"correct128|{r}"].to_numpy(int)[m] - stop[m]).mean() - pf.W * P[0][r]) for r in pf.RESTORE}
            best = max(gains, key=gains.get)
            g.table[key] = best if gains[best] > g.min_gain else "none"
        pf.FEATURES = g.features
        self.mode, self.tau = pf.tune(tr, g.choose(tr), P)
        return self


class PerKey(p4.TableDesign):
    def __init__(self, model, cols, feature_cost, menu, target):
        super().__init__(cols, target, menu, feature_cost)
        self.fixed = model

    def fit(self, tr, P):
        self.model = self.fixed
        predicted = self.model.predict(tr[list(self.features)].to_numpy(float))
        self.default = p4.best_choice(tr, P, self.menu)
        self.table = {}
        for key in sorted(set(predicted)):
            m = predicted == key
            self.table[key] = p4.best_choice(tr[m], P, self.menu) if m.sum() >= p4.MIN_STATES else self.default
        return self


def main(menu_name, out_path, designs):
    menu = p3.MENUS[menu_name]
    pf.MENU, pf.RESTORE = menu, menu[1:]
    P, _ = p3.prices(menu)
    print("prices@128", pf.r4(P[0]), flush=True)
    w = pf.load(extra=("ref", "learned", "task", "task2"))
    w = w.merge(pd.read_csv(pf.OUT / "dev_features_v2.csv"), on=["source_sha256", "axis", "severity"], how="left",
                validate="one_to_one")
    folds = list(GroupKFold(5).split(w, groups=w.source_sha256))
    cas, fix = [], []
    for tr, va in folds:
        cas.append(pf.Cascade(False).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
        fix.append(pf.Cascade(True).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
    cascade, fixed = pd.concat(cas).loc[w.index], pd.concat(fix).loc[w.index]
    report, prices_cache = {}, {}
    for spec in designs:
        kind, target, fset = spec.split("|")
        cols = SETS[fset]
        if fset not in prices_cache:
            prices_cache[fset] = feature_price(fset)
        fc = prices_cache[fset]
        model = recogniser(cols, target)
        make = (lambda: Global(model, cols, fc)) if kind == "global" else (lambda: PerKey(model, cols, fc, menu, target))
        applied = pd.concat([make().fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va])
                             for tr, va in folds]).loc[w.index]
        m = pf.metrics(w, applied, cascade, fixed, P)
        loco = {}
        for c in sorted(set(w.category)):
            inside = (w.category == c).to_numpy()
            loco[c] = float(make().fit(w[~inside], P).apply(w[inside], P).utility.mean())
        deploy = g2.deployment_feasibility(applied, target_risk=p3.REVIEW_TARGET)
        rl = pf.rules(m, loco, deploy)
        rec = {"feature_price_units": fc, **pf.r4(m), "loco": pf.r4(loco),
               "deployment": [pf.r4({k: v for k, v in h.items() if k in ("evaluation_coverage", "evaluation_selective_risk")})
                              for h in deploy["halves"]],
               "by_category_over_cascade": pf.r4({c: applied.utility[g.index].mean() - cascade.utility[g.index].mean()
                                                  for c, g in w.groupby("category")}),
               "restorations_used": applied.restoration.value_counts().to_dict(),
               "rules": rl, "qualifies": all(rl.values()), "failed": [k for k, v in rl.items() if not v]}
        report[spec] = rec
        print(f"\n{menu_name} {spec} (features {fc:.3f} units): failed {rec['failed']}", flush=True)
        print(json.dumps({k: rec[k] for k in ("gain_over_stop", "gain_over_cascade_at_mix", "harm_at_half_anomalous",
                                              "restoration_rate", "restoration_harm_reduction", "min_restored_per_category",
                                              "headroom", "loco", "by_category_over_cascade", "deployment",
                                              "restorations_used")}), flush=True)
    with open(out_path, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
