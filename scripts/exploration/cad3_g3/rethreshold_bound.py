"""Report-only UPPER BOUND (in-sample on development, true axis): how much leave-one-category-out utility a
condition-aware decision threshold per (category, look size, restoration, axis) could add. Variant A re-thresholds
restored views only; B also the unrestored second look. STOP keeps its original threshold. Not evidence."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import pilot_full as pf, pilot_full3 as p3, pilot_full6 as p6

menu_name, fset, variant = sys.argv[1], sys.argv[2], sys.argv[3]
menu = p3.MENUS[menu_name]
pf.MENU, pf.RESTORE = menu, menu[1:]
P, _ = p3.prices(menu)
fc = .02  # placeholder price, same for every variant
w = pf.load(extra=("task", "task2")).merge(pd.read_csv(pf.OUT / "dev_features_v2.csv"), on=["source_sha256", "axis", "severity"])
cols = p6.SETS[fset]
model = p6.recogniser(cols, "axis")


def best_threshold(p, y):
    cand = np.unique(np.concatenate([p, [0., 1.]]))
    acc = [((p >= t).astype(int) == y).mean() for t in cand]
    return cand[int(np.argmax(acc))]


def rethreshold(w):
    w = w.copy()
    targets = [(s, r) for s in (128, 512) for r in menu if r != "none" or (variant == "B" and s == 512)]
    for (c, a), g in w.groupby(["category", "axis"]):
        y = g.label.to_numpy(int)
        for s, r in targets:
            p = g[f"p{s}|{r}"].to_numpy()
            t = best_threshold(p, y)
            w.loc[g.index, f"correct{s}|{r}"] = ((p >= t).astype(int) == y).astype(int)
    return w


def loco(w):
    out = {}
    for c in sorted(set(w.category)):
        inside = (w.category == c).to_numpy()
        out[c] = round(float(p6.Global(model, cols, fc).fit(w[~inside], P).apply(w[inside], P).utility.mean()), 4)
    return out

print("original", loco(w), flush=True)
print("rethresholded", variant, loco(rethreshold(w)), flush=True)
