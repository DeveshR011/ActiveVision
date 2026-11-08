"""Report-only: pass_probability for pilot_full8 designs (recalibrated looks, priced depth-6 recogniser): per category
held-out utility, a source bootstrap at the hold-out's size (100 normal + 50 anomalous) of the chance all seven clear
0.01 (frozen floor) and 0.015 (development margin), and an axis breakdown for named categories. Upper bound; not evidence.
Usage: pass_probability8.py <menu> <kind> <fc> <global|perkey> [category to break down ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, str(Path(__file__).parent))
import pilot_full as pf, pilot_full3 as p3, pilot_full6 as p6, pilot_full8 as p8

menu_name, kind, fc, design = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
show = set(sys.argv[5:])
menu = p3.MENUS[menu_name]
pf.MENU, pf.RESTORE = menu, menu[1:]
P, _ = p3.prices(menu)
cols = p6.SETS["v2"]
T = pd.read_csv(pf.OUT / "recogniser_train_features_v3.csv")
model = HistGradientBoostingClassifier(max_iter=300, max_depth=6, random_state=0).fit(T[list(cols)].to_numpy(float), T.axis)
w = p8.recalibrate(pf.load(extra=("task", "task2")), kind, menu, model, cols)
w = w.merge(pd.read_csv(pf.OUT / "dev_features_v2.csv"), on=["source_sha256", "axis", "severity"])
if design.startswith("robust"):  # robust-<perkey|global>-<median|trim|min>: per-category aggregate when fitting
    import pilot_full7 as p7
    _, rkind, agg = design.split("-")
    reduce = {"median": np.median, "min": np.min, "trim": lambda v: np.sort(v)[:-1].mean()}[agg]

    def aggregate(part, rf, rs, tau, P):
        u = pf.outcome(part, rf, rs, tau, P).utility.to_numpy()
        return float(reduce(pd.Series(u).groupby(part.category.to_numpy()).mean().to_numpy()))
    p7.median_over_categories = aggregate
    make = lambda: p7.Robust(model, cols, fc, menu, rkind)  # noqa: E731
    design = rkind
elif design == "global":
    make = lambda: p6.Global(model, cols, fc)  # noqa: E731
else:
    make = lambda: p6.PerKey(model, cols, fc, menu, "axis")  # noqa: E731
rng = np.random.default_rng(0)
B = 4000
hits = {.01: np.ones(B, bool), .015: np.ones(B, bool)}
pd.set_option("display.width", 220)
for c in sorted(set(w.category)):
    inside = (w.category == c).to_numpy()
    d = make().fit(w[~inside], P)
    out = d.apply(w[inside], P)
    wi = w[inside]
    out["label"], out["axis"] = wi.label.to_numpy(), wi.axis.to_numpy()
    per = out.groupby("source_sha256").agg(u=("utility", "mean"), label=("label", "first"))
    normal, anom = per.u[per.label == 0].to_numpy(), per.u[per.label == 1].to_numpy()
    draws = np.array([np.concatenate([rng.choice(normal, 100), rng.choice(anom, 50)]).mean() for _ in range(B)])
    for t in hits:
        hits[t] &= draws >= t
    print(f"{c}: dev {per.u.mean():+.4f}  sd {draws.std():.4f}  P(>=0.01) {np.mean(draws >= .01):.2f}  "
          f"P(>=0.015) {np.mean(draws >= .015):.2f}", flush=True)
    if c in show:
        if design == "perkey":
            print("   table", d.table, "default", getattr(d, "default", None))
        out["dc"] = out.final_correct - out.stop_correct
        print(out.groupby("axis").agg(u=("utility", "mean"), dc=("dc", "mean"), cost=("cost", "mean"),
                                      re=("reinspect", "mean")).round(4).to_string())
        print(out.groupby(["axis", "restoration"]).size().unstack(fill_value=0).to_string())
print(f"P(all seven >= 0.01) {hits[.01].mean():.3f}; P(all seven >= 0.015) {hits[.015].mean():.3f}")
